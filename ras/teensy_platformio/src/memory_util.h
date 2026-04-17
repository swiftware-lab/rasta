#pragma once

#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

uint32_t getFreeHeap(void);

uint32_t getStackUsage(void);

void updateMemoryPeak(void);

void printMemorySummary(uint32_t solver_workspace_bytes);

#ifdef __cplusplus
}
#endif
