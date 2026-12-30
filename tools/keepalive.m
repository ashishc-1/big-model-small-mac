// Keeps the GPU clock up by running one tiny spinning threadgroup back to back. Exits when its parent goes away or after N seconds.
#import <Metal/Metal.h>
#import <Foundation/Foundation.h>
#include <unistd.h>
int main(int c, char **v) { @autoreleasepool {
    int iters = c > 1 ? atoi(v[1]) : 20000; double limit = c > 2 ? atof(v[2]) : 60; pid_t pp = getppid();
    id<MTLDevice> d = MTLCreateSystemDefaultDevice(); NSError *e = nil;
    id<MTLLibrary> l = [d newLibraryWithSource:@"#include <metal_stdlib>\nusing namespace metal; kernel void k(device uint *o [[buffer(0)]], constant uint &n [[buffer(1)]], uint i [[thread_position_in_grid]]) { uint x = i + o[0]; for (uint j = 0; j < n; j++) x = x * 1664525u + 1013904223u; o[0] = x; }" options:nil error:&e];
    id<MTLComputePipelineState> p = [d newComputePipelineStateWithFunction:[l newFunctionWithName:@"k"] error:&e]; if (!p) { NSLog(@"%@", e); return 1; }
    id<MTLCommandQueue> q = [d newCommandQueue]; id<MTLBuffer> b = [d newBufferWithLength:64 options:MTLResourceStorageModeShared]; uint n = iters;
    NSDate *t0 = [NSDate date]; long cnt = 0; id<MTLCommandBuffer> prev = nil;
    while (-[t0 timeIntervalSinceNow] < limit && getppid() == pp) { @autoreleasepool {
        id<MTLCommandBuffer> cb = [q commandBuffer]; id<MTLComputeCommandEncoder> en = [cb computeCommandEncoder];
        [en setComputePipelineState:p]; [en setBuffer:b offset:0 atIndex:0]; [en setBytes:&n length:4 atIndex:1];
        [en dispatchThreads:MTLSizeMake(1,1,1) threadsPerThreadgroup:MTLSizeMake(1,1,1)]; [en endEncoding]; [cb commit];
        [prev waitUntilCompleted]; prev = cb; cnt++; } }
    fprintf(stderr, "keepalive: %ld buffers, %.0f us each\n", cnt, 1e6 * -[t0 timeIntervalSinceNow] / cnt);
} return 0; }
