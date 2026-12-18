// RUN: triton-opt %s -tritongpu-hoist-tmem-alloc="post-pipeline=true" -canonicalize --verify-each | FileCheck %s

// A runtime-predicated TMEM store cannot be rotated: if the predicate is
// false both stores are skipped and the post-loop tmem_load would read stale
// TMEM. Keep the loop-carried value and the store.
// CHECK-LABEL: @runtime_predicated_tmem_store
// CHECK-NOT: ttng.tmem_store
// CHECK: scf.for
#blocked = #ttg.blocked<{sizePerThread = [1, 128], threadsPerWarp = [32, 1], warpsPerCTA = [4, 1], order = [1, 0]}>
#tmem = #ttng.tensor_memory_encoding<blockM = 128, blockN = 128, colStride = 1>
module attributes {"ttg.num-ctas" = 1 : i32, "ttg.num-warps" = 4 : i32, ttg.target = "cuda:100", "ttg.threads-per-warp" = 32 : i32} {
  tt.func @runtime_predicated_tmem_store(%n: i32, %cond: i1, %init: tensor<128x128xf32, #blocked>) -> tensor<128x128xf32, #blocked> {
    %c0 = arith.constant 0 : i32
    %c1 = arith.constant 1 : i32
    %zero = arith.constant dense<0.0> : tensor<128x128xf32, #blocked>
    %acc, %tok0 = ttng.tmem_alloc : () -> (!ttg.memdesc<128x128xf32, #tmem, #ttng.tensor_memory, mutable>, !ttg.async.token)
    %last:2 = scf.for %i = %c0 to %n step %c1 iter_args(%tok = %tok0, %val = %zero) -> (!ttg.async.token, tensor<128x128xf32, #blocked>) : i32 {
      %st = ttng.tmem_store %val, %acc[%tok], %cond : tensor<128x128xf32, #blocked> -> !ttg.memdesc<128x128xf32, #tmem, #ttng.tensor_memory, mutable>
      scf.yield %st, %init : !ttg.async.token, tensor<128x128xf32, #blocked>
    }
    tt.return %last#1 : tensor<128x128xf32, #blocked>
  }
}
