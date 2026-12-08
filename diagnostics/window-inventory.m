#import <Cocoa/Cocoa.h>
#import <CoreGraphics/CoreGraphics.h>
int main(int argc,char**argv){ if(argc!=2)return 2; @autoreleasepool {
    NSMutableArray* rows=[NSMutableArray array];
    NSArray* wins=CFBridgingRelease(CGWindowListCopyWindowInfo(kCGWindowListOptionAll,kCGNullWindowID));
    for(NSDictionary* w in wins) if([w[(id)kCGWindowOwnerPID] intValue]==atoi(argv[1])){
        [rows addObject:@{@"id":w[(id)kCGWindowNumber],@"pid":w[(id)kCGWindowOwnerPID],@"owner":w[(id)kCGWindowOwnerName]?:@"",@"title":w[(id)kCGWindowName]?:@"",@"bounds":w[(id)kCGWindowBounds],@"layer":w[(id)kCGWindowLayer],@"visible":w[(id)kCGWindowIsOnscreen]?:@NO}];
    }
    NSData* json=[NSJSONSerialization dataWithJSONObject:rows options:NSJSONWritingPrettyPrinted error:nil];fwrite(json.bytes,1,json.length,stdout);
}}
