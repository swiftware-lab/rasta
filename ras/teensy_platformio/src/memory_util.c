#include "memory_util.h"
#include <stdlib.h>
#include <stdio.h>

extern void *sbrk(int incr);

extern uint32_t _estack;

#define TEENSY_RAM2_END  0x20280000UL

static uint32_t s_peak_stack_usage = 0;
static uint32_t s_min_free_heap = 0xFFFFFFFFUL;

uint32_t getFreeHeap(void) {
    void *heap_end = sbrk(0);
    uint32_t heap_addr = (uint32_t)heap_end;
    if (heap_addr >= TEENSY_RAM2_END) return 0;
    return TEENSY_RAM2_END - heap_addr;
}

uint32_t getStackUsage(void) {
    volatile char stack_marker;
    uint32_t sp = (uint32_t)&stack_marker;
    uint32_t stack_top = (uint32_t)&_estack;
    if (sp >= stack_top) return 0;
    return stack_top - sp;
}

void updateMemoryPeak(void) {
    uint32_t free_h = getFreeHeap();
    uint32_t stack_u = getStackUsage();
    if (free_h < s_min_free_heap) s_min_free_heap = free_h;
    if (stack_u > s_peak_stack_usage) s_peak_stack_usage = stack_u;
}

void printMemorySummary(uint32_t solver_workspace_bytes) {
    uint32_t free_h = getFreeHeap();
    uint32_t stack_u = getStackUsage();
    if (s_min_free_heap != 0xFFFFFFFFUL) {
        printf("RAM: free_heap=%lu peak_stack_used=%lu min_free_heap=%lu",
               (unsigned long)free_h, (unsigned long)s_peak_stack_usage,
               (unsigned long)s_min_free_heap);
    } else {
        printf("RAM: free_heap=%lu stack_used=%lu",
               (unsigned long)free_h, (unsigned long)stack_u);
    }
    if (solver_workspace_bytes > 0) {
        printf(" solver_workspace=%lu", (unsigned long)solver_workspace_bytes);
    }
    printf("\n");
}
