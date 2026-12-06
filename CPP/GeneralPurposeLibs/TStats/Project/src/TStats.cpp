#include "TStats.h"
#include "xstring.h"
#include "Date.h"
#include "xvector.h"
#include "Stat/AVG.h"
#include "Stat/ZEA.h"
#include "Stat/Omaha.h"
#include "Stat/RSI.h"
#include "Stat/STOCH.h"
#include "Stat/Normals.h"
#include "Stat/MAD.h"
#include "Stat/SD.h"
#include "Stat/ZScore.h"


namespace RA
{
    TStats::TStats(xint FnMaxSize, xvector<RA::EStatOpt> FvOptions):
        MnMaxSize(FnMaxSize),
        MvDequePtr(MKP<std::deque<std::pair<xp<RA::Date>, double>>>()),
        MmMapPtr(MKP<xmap<xp<RA::Date>, double>>())
    {
        for(const auto& LeOption: FvOptions)
        {
            switch (LeOption)
            {
            case RA::EStatOpt::AVG:
                MvStats << MKP<RA::StatAVG>(RA::EStatOpt::AVG, MvDequePtr, MmMapPtr);
                MmStats.AddPair(RA::EStatOpt::AVG, MvStats.LastPtr());
                break;
            case RA::EStatOpt::ZEA:
                MvStats << MKP<RA::StatZEA>(RA::EStatOpt::ZEA, MvDequePtr, MmMapPtr);
                MmStats.AddPair(RA::EStatOpt::ZEA, MvStats.LastPtr());
                break;
            case RA::EStatOpt::Omaha:
                MvStats << MKP<RA::StatOmaha>(RA::EStatOpt::Omaha, MvDequePtr, MmMapPtr);
                MmStats.AddPair(RA::EStatOpt::Omaha, MvStats.LastPtr());
                break;
            case RA::EStatOpt::RSI:
                MvStats << MKP<RA::StatRSI>(RA::EStatOpt::RSI, MvDequePtr, MmMapPtr);
                MmStats.AddPair(RA::EStatOpt::RSI, MvStats.LastPtr());
                break;
            case RA::EStatOpt::STOCH:
                MvStats << MKP<RA::StatSTOCH>(RA::EStatOpt::STOCH, MvDequePtr, MmMapPtr);
                MmStats.AddPair(RA::EStatOpt::STOCH, MvStats.LastPtr());
                break;
            case RA::EStatOpt::Normals:
                MvStats << MKP<RA::StatNormals>(RA::EStatOpt::Normals, MvDequePtr, MmMapPtr);
                MmStats.AddPair(RA::EStatOpt::Normals, MvStats.LastPtr());
                break;
            case RA::EStatOpt::MAD:
                MvStats << MKP<RA::StatMAD>(RA::EStatOpt::MAD, MvDequePtr, MmMapPtr);
                MmStats.AddPair(RA::EStatOpt::MAD, MvStats.LastPtr());
                break;
            case RA::EStatOpt::SD:
                MvStats << MKP<RA::StatSD>(RA::EStatOpt::SD, MvDequePtr, MmMapPtr);
                MmStats.AddPair(RA::EStatOpt::SD, MvStats.LastPtr());
                break;
            case RA::EStatOpt::ZScore:
                MvStats << MKP<RA::StatZScore>(RA::EStatOpt::ZScore, MvDequePtr, MmMapPtr);
                MmStats.AddPair(RA::EStatOpt::ZScore, MvStats.LastPtr());
                break;
            }
        }
    }

    void TStats::AddNewValue(const xp<RA::Date> FoDatePtr, const double FnValue)
    {
        GET(MvDeque);
        GET(MmMap);
        MvDeque.push_back(std::make_pair(FoDatePtr, FnValue)); // emplace back (newest)
        MmMap[FoDatePtr] = FnValue;
        if (MvDeque.size() > MnMaxSize)
        {
            const auto& LpOldest = MvDeque.front(); // pop front (oldest)
            MmMap.erase(LpOldest.first);
            MvDeque.pop_front();
        }
        for (auto& LoStatPtr : MvStats)
            LoStatPtr->Update();
    }
}