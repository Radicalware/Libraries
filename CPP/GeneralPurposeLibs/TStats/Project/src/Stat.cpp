#include "Stat.h"
#include "Memory.h"


namespace RA
{
     Stat::Stat(
        const RA::EStatOpt FeOpt,
        const xp<std::deque<std::pair<xp<RA::Date>, double>>>& FvDequePtr,
        const xp<xmap<xp<RA::Date>, double>>& FvMapPtr
    ):
        MeStat(FeOpt),
        MoBase(FvDequePtr, FvMapPtr),
        MoStat(MKP< std::deque<std::pair<xp<RA::Date>, double>>>(), MKP<xmap<xp<RA::Date>, double>>())
    {

    }

    Stat::Wrap::Wrap(
        const xp<std::deque<std::pair<xp<RA::Date>, double>>> FvDequePtr,
        const xp<xmap<xp<RA::Date>, double>> FvMapPtr) :
        MvDequePtr(FvDequePtr),
        MmMapPtr(FvMapPtr)
    {

    }
}