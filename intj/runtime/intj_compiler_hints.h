#pragma once

#define INTJ_ALWAYS_INLINE __attribute__((always_inline)) inline

#define INTJ_LIKELY(x) __builtin_expect(!!(x), 1)
#define INTJ_UNLIKELY(x) __builtin_expect(!!(x), 0)
