#include "Threads.h"

void RA::Threads::SetThreadCount(int FInt)
{
    // Allow oversubscription (FInt > CPUThreads) for I/O-bound workloads
    // where threads spend most of their time blocked on network/disk.
    if (FInt > 0)
        Allowed = FInt;
    else
        Allowed = CPUThreads;
}

