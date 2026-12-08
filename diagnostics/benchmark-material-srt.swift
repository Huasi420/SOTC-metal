import Foundation
import Metal

// The fixture supplies synthetic vertices, constants, and textures to the actual cached
// G-buffer shader. Both runs encode the same render pass on the same textures.
guard CommandLine.arguments.count == 2 else {
    fatalError("Usage: swift benchmark-material-srt.swift <packed facade Metal cache entry>")
}
let cache = try String(contentsOfFile: CommandLine.arguments[1], encoding: .utf8)
let marker = "// ---- MSL\n"
guard let payload = cache.range(of: marker) else { fatalError("Missing Metal cache payload") }
let source = String(cache[payload.upperBound...])
let flatTable = try NSRegularExpression(pattern: #"\bconst device (\w+& srt_flatbuf\b)"#)
let sourceRange = NSRange(source.startIndex..., in: source)
let candidate = flatTable.stringByReplacingMatches(in: source, range: sourceRange,
                                                   withTemplate: "constant $1")
precondition(source != candidate, "The selected shader must read a device descriptor table")
let fragmentKeyword = try NSRegularExpression(pattern: #"(?m)^fragment "#)
let earlyTests = fragmentKeyword.stringByReplacingMatches(in: source, range: sourceRange,
                                                           withTemplate: "[[early_fragment_tests]] fragment ")
precondition(source != earlyTests && !source.contains("discard_fragment") &&
             !source.contains("[[depth(") && !source.contains("[[sample_mask]]"),
             "The selected shader must have fixed depth and coverage")
let flatEntry = cache.split(separator: "\n").first { $0.hasPrefix("// entry ") }!.dropFirst(9)

let inputPattern = try NSRegularExpression(
    pattern: #"float4 (\w+) \[\[user\(locn(\d+)\)(, flat)?\]\];"#)
let inputFields = inputPattern.matches(in: source, range: sourceRange).map { match in
    let field = String(source[Range(match.range(at: 1), in: source)!])
    let location = Int(source[Range(match.range(at: 2), in: source)!])!
    let attribute = "user(locn\(location))" + (match.range(at: 3).location == NSNotFound ? "" : ", flat")
    return (field, location, attribute)
}
precondition(inputFields.count == 20, "Fixture expects the packed façade fragment signature")
let fields = inputFields.map { "    float4 \($0.0) [[\($0.2)]];" }.joined(separator: "\n")
let assignments = inputFields.map { field, location, _ in
    if location < 4 {
        return "    out.\(field) = as_type<float4>(uint4(\(location == 0 ? "0u" : "packed"), packed, packed, packed));"
    }
    let byte = (location - 4) % 4
    let lane = (location - 4) / 4 == 0 ? "0u" : "packed"
    return "    out.\(field) = float4(((uint4(\(lane), packed, packed, packed) >> \(byte * 8)u) & 255u));"
}.joined(separator: "\n")
let vertexSource = """
    #include <metal_stdlib>
    using namespace metal;
    struct FixtureVertex {
        float4 position [[position]];
    \(fields)
    };
    vertex FixtureVertex fixture_vertex(uint id [[vertex_id]], uint instance [[instance_id]]) {
        constexpr float2 points[] = {float2(-1, -1), float2(3, -1), float2(-1, 3)};
        uint low = uint(as_type<ushort>(half(0.25 + float(id) * 0.125)));
        uint packed = 0x38000000u | low;
        FixtureVertex out;
        out.position = float4(points[id], instance == 0 ? 0.5 : 0.75, 1);
    \(assignments)
        return out;
    }
    """

let device = MTLCreateSystemDefaultDevice()!
let queue = device.makeCommandQueue()!
let width = 1920
let height = 1080
let formats: [MTLPixelFormat] = [.r32Uint, .r32Uint, .r32Uint, .r32Uint,
                                 .rg16Float, .rg32Uint, .r32Uint]
let perPixel = [4, 4, 4, 4, 4, 8, 4]
let options = MTLCompileOptions()
options.languageVersion = .version3_1
options.preserveInvariance = source.contains(", invariant]]")
if #available(macOS 15.0, *) {
    options.mathMode = .fast
}
let vertex = try device.makeLibrary(source: vertexSource, options: options)
let names = ["device", "constant", "early-depth-stencil"]
let pipelines = try [source, candidate, earlyTests].map { msl -> MTLRenderPipelineState in
    let fragment = try device.makeLibrary(source: msl, options: options)
    let desc = MTLRenderPipelineDescriptor()
    desc.vertexFunction = vertex.makeFunction(name: "fixture_vertex")
    desc.fragmentFunction = fragment.makeFunction(name: String(flatEntry))
    desc.depthAttachmentPixelFormat = .depth32Float_stencil8
    desc.stencilAttachmentPixelFormat = .depth32Float_stencil8
    for (slot, format) in formats.enumerated() { desc.colorAttachments[slot].pixelFormat = format }
    return try device.makeRenderPipelineState(descriptor: desc)
}

let targets = formats.map { format -> MTLTexture in
    let desc = MTLTextureDescriptor.texture2DDescriptor(pixelFormat: format, width: width,
                                                       height: height, mipmapped: false)
    desc.usage = [.renderTarget]
    desc.storageMode = .shared
    return device.makeTexture(descriptor: desc)!
}
let depthDesc = MTLTextureDescriptor.texture2DDescriptor(pixelFormat: .depth32Float_stencil8,
                                                        width: width, height: height, mipmapped: false)
depthDesc.usage = [.renderTarget]
depthDesc.storageMode = .private
let depth = device.makeTexture(descriptor: depthDesc)!
let stencil = MTLStencilDescriptor()
stencil.stencilCompareFunction = .always
stencil.depthStencilPassOperation = .replace
let tests = MTLDepthStencilDescriptor()
tests.depthCompareFunction = .equal
tests.frontFaceStencil = stencil
tests.backFaceStencil = stencil
let testState = device.makeDepthStencilState(descriptor: tests)!
let stencilStride = (width + 255) & ~255
let stencilReadback = device.makeBuffer(length: stencilStride * height, options: .storageModeShared)!
let textures = (0..<13).map { slot -> MTLTexture in
    let desc = MTLTextureDescriptor.texture2DDescriptor(pixelFormat: .rgba8Unorm, width: 64,
                                                       height: 64, mipmapped: false)
    desc.usage = [.shaderRead]
    desc.storageMode = .shared
    let texture = device.makeTexture(descriptor: desc)!
    var pixels = [UInt8](repeating: 0, count: 64 * 64 * 4)
    for i in 0..<pixels.count {
        pixels[i] = UInt8(32 + ((i * 19 + slot * 13) % 192))
    }
    texture.replace(region: MTLRegionMake2D(0, 0, 64, 64), mipmapLevel: 0, withBytes: pixels,
                    bytesPerRow: 256)
    return texture
}
let samplerDesc = MTLSamplerDescriptor()
samplerDesc.minFilter = .linear
samplerDesc.magFilter = .linear
samplerDesc.sAddressMode = .repeat
samplerDesc.tAddressMode = .repeat
let sampler = device.makeSamplerState(descriptor: samplerDesc)!
var push = [UInt32](repeating: 0, count: 32)
push[31] = UInt32(width | height << 16)
let material = [UInt32](repeating: Float(0.5).bitPattern, count: 128)
let table = (0..<128).map { (Float($0 % 11 + 1) / 16).bitPattern }
let buffers = [push, material, table].map { words in
    device.makeBuffer(bytes: words, length: words.count * MemoryLayout<UInt32>.stride)!
}

enum Submission {
    case single
    case paired(split: Bool, overlapping: Bool)
}

func draw(_ index: Int, occluded: Int = 1, readStencil: Bool = false,
          submission: Submission = .single) -> Double {
    let pass = MTLRenderPassDescriptor()
    for (slot, target) in targets.enumerated() {
        pass.colorAttachments[slot].texture = target
        pass.colorAttachments[slot].loadAction = .clear
        pass.colorAttachments[slot].storeAction = .store
    }
    pass.depthAttachment.texture = depth
    pass.depthAttachment.loadAction = .clear
    pass.depthAttachment.storeAction = .store
    pass.depthAttachment.clearDepth = 0.5
    pass.stencilAttachment.texture = depth
    pass.stencilAttachment.loadAction = .clear
    pass.stencilAttachment.storeAction = .store
    pass.stencilAttachment.clearStencil = 3
    let command = queue.makeCommandBuffer()!
    func encode(_ regions: [MTLScissorRect]) {
        let encoder = command.makeRenderCommandEncoder(descriptor: pass)!
        encoder.setRenderPipelineState(pipelines[index])
        encoder.setDepthStencilState(testState)
        for (slot, buffer) in buffers.enumerated() {
            encoder.setFragmentBuffer(buffer, offset: 0, index: slot)
        }
        for (slot, texture) in textures.enumerated() { encoder.setFragmentTexture(texture, index: slot) }
        for slot in 0..<2 { encoder.setFragmentSamplerState(sampler, index: slot) }
        for region in regions {
            encoder.setScissorRect(region)
            encoder.setStencilReferenceValue(7)
            encoder.drawPrimitives(type: .triangle, vertexStart: 0, vertexCount: 3)
            encoder.setStencilReferenceValue(11)
            for _ in 0..<occluded {
                encoder.drawPrimitives(type: .triangle, vertexStart: 0, vertexCount: 3,
                                       instanceCount: 1, baseInstance: 1)
            }
        }
        encoder.endEncoding()
    }
    let full = MTLScissorRect(x: 0, y: 0, width: width, height: height)
    switch submission {
    case .single:
        encode([full])
    case let .paired(split, overlapping):
        let left = MTLScissorRect(x: 0, y: 0, width: width / 2, height: height)
        let right = MTLScissorRect(x: width / 2, y: 0, width: width - width / 2, height: height)
        let regions = overlapping ? [full, full] : [left, right]
        if split {
            encode([regions[0]])
            for slot in targets.indices { pass.colorAttachments[slot].loadAction = .load }
            pass.depthAttachment.loadAction = .load
            pass.stencilAttachment.loadAction = .load
            encode([regions[1]])
        } else {
            encode(regions)
        }
    }
    if readStencil {
        let blit = command.makeBlitCommandEncoder()!
        blit.copy(from: depth, sourceSlice: 0, sourceLevel: 0,
                  sourceOrigin: MTLOrigin(x: 0, y: 0, z: 0),
                  sourceSize: MTLSize(width: width, height: height, depth: 1),
                  to: stencilReadback, destinationOffset: 0, destinationBytesPerRow: stencilStride,
                  destinationBytesPerImage: stencilStride * height, options: .stencilFromDepthStencil)
        blit.endEncoding()
    }
    command.commit()
    command.waitUntilCompleted()
    precondition(command.status == .completed, String(describing: command.error))
    return (command.gpuEndTime - command.gpuStartTime) * 1000
}

func fingerprints() -> [UInt64] {
    return zip(targets, perPixel).map { texture, stride in
        var row = [UInt8](repeating: 0, count: width * stride)
        var hash: UInt64 = 14695981039346656037
        for y in 0..<height {
            texture.getBytes(&row, bytesPerRow: row.count, from: MTLRegionMake2D(0, y, width, 1),
                             mipmapLevel: 0)
            for byte in row {
                hash = (hash ^ UInt64(byte)) &* 1099511628211
            }
        }
        return hash
    }
}

_ = draw(0, readStencil: true)
func validateStencil() {
    let values = stencilReadback.contents().assumingMemoryBound(to: UInt8.self)
    for y in 0..<height {
        for x in 0..<width {
            precondition(values[y * stencilStride + x] == 7, "Unexpected stencil output")
        }
    }
}
validateStencil()
let originalOutput = fingerprints()
print("Original attachment hashes: \(originalOutput)")
for index in 1..<pipelines.count {
    _ = draw(index, readStencil: true)
    validateStencil()
    let candidateOutput = fingerprints()
    print("\(names[index]) attachment hashes: \(candidateOutput)")
    precondition(candidateOutput == originalOutput, "The seven render attachments must match")
}
print("All stencil samples matched the expected value 7")
for overlapping in [false, true] {
    for split in [false, true] {
        _ = draw(0, readStencil: true, submission: .paired(split: split, overlapping: overlapping))
        validateStencil()
        precondition(fingerprints() == originalOutput, "Two draws must preserve the attachments")
    }
}
print("Paired draws matched all seven color targets and stencil")

func printTiming(_ name: String, _ times: [Double]) {
    let sorted = times.sorted()
    let midpoint = sorted.count / 2
    let median = (sorted[midpoint - 1] + sorted[midpoint]) / 2
    print("\(name) GPU ms median=\(median) range=\(sorted.first!)...\(sorted.last!)")
}

for occluded in [0, 8] {
    print("One visible draw and \(occluded) depth-rejected draws")
    var timings = Array(repeating: [Double](), count: pipelines.count)
    for round in 0..<24 {
        for step in 0..<pipelines.count {
            let index = (round + step) % pipelines.count
            timings[index].append(draw(index, occluded: occluded))
        }
    }
    for (index, times) in timings.enumerated() {
        printTiming(names[index], times)
        if index != 0 {
            let deltas = zip(times, timings[0]).map { $0 - $1 }
            printTiming("\(names[index]) minus device", deltas)
        }
    }
}

for overlapping in [false, true] {
    print("Attachment store and reload: \(overlapping ? "overlapping" : "disjoint") draws")
    var splitTimings = [[Double](), [Double]()]
    for pair in 0..<24 {
        for step in 0..<2 {
            let index = (pair + step) % 2
            splitTimings[index].append(draw(0, occluded: 0,
                submission: .paired(split: index == 1, overlapping: overlapping)))
        }
    }
    printTiming("one encoder", splitTimings[0])
    printTiming("two encoders", splitTimings[1])
    printTiming("two encoders minus one", zip(splitTimings[1], splitTimings[0]).map { $0 - $1 })
}
