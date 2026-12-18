// RUN: triton-opt %s -tritongpu-assign-latencies=num-stages=3 -tritongpu-schedule-loops -tritongpu-pipeline -canonicalize --verify-each | FileCheck %s
//
// The MMA has a runtime predicate, so the accumulator cannot be multibuffered
// as if its overwrite were unconditional.
// CHECK-LABEL: tt.func @tc_gen5_mma_pred_read
// CHECK-NOT: ttg.memdesc<2x128x128xf32
// CHECK: ttng.tmem_alloc : () -> (!ttg.memdesc<128x128xf32,
// CHECK-NOT: ttg.memdesc<2x128x128xf32
#blocked = #ttg.blocked<{sizePerThread = [1, 128], threadsPerWarp = [32, 1], warpsPerCTA = [4, 1], order = [1, 0]}>
#shared = #ttg.nvmma_shared<{swizzlingByteWidth = 128, transposed = false, elementBitWidth = 16}>
#smem = #ttg.shared_memory
#tmem = #ttng.tensor_memory_encoding<blockM = 128, blockN = 128, colStride = 1>
module attributes {"ttg.num-warps" = 4 : i32, "ttg.num-ctas" = 1 : i32} {
  tt.func @tc_gen5_mma_pred_read(%a: !ttg.memdesc<128x128xf16, #shared, #smem>, %b: !ttg.memdesc<128x128xf16, #shared, #smem>, %out: tensor<128x128x!tt.ptr<f32>, #blocked>, %n: i32, %pred: i1) {
    %true = arith.constant true
    %false = arith.constant false
    %c0 = arith.constant 0 : i32
    %c1 = arith.constant 1 : i32
    %c3 = arith.constant 3 : i32
    %zero = arith.constant dense<0.0> : tensor<128x128xf32, #blocked>
    %acc, %init = ttng.tmem_alloc : () -> (!ttg.memdesc<128x128xf32, #tmem, #ttng.tensor_memory, mutable>, !ttg.async.token)
    %init_store = ttng.tmem_store %zero, %acc[%init], %true : tensor<128x128xf32, #blocked> -> !ttg.memdesc<128x128xf32, #tmem, #ttng.tensor_memory, mutable>
    %last:2 = scf.for %i = %c0 to %n step %c1 iter_args(%tok = %init_store, %use_acc = %false) -> (!ttg.async.token, i1) : i32 {
      %mma = ttng.tc_gen5_mma %a, %b, %acc[%tok], %use_acc, %pred : !ttg.memdesc<128x128xf16, #shared, #smem>, !ttg.memdesc<128x128xf16, #shared, #smem>, !ttg.memdesc<128x128xf32, #tmem, #ttng.tensor_memory, mutable>
      %mod = arith.andi %i, %c3 : i32
      %read = arith.cmpi eq, %mod, %c3 : i32
      %done = scf.if %read -> !ttg.async.token {
        %v, %v_tok = ttng.tmem_load %acc[%mma] : !ttg.memdesc<128x128xf32, #tmem, #ttng.tensor_memory, mutable> -> tensor<128x128xf32, #blocked>
        tt.store %out, %v : tensor<128x128x!tt.ptr<f32>, #blocked>
        scf.yield %v_tok : !ttg.async.token
      } else {
        scf.yield %mma : !ttg.async.token
      }
      %next_use = arith.select %read, %false, %true : i1
      scf.yield %done, %next_use : !ttg.async.token, i1
    }
    tt.return
  }
}
