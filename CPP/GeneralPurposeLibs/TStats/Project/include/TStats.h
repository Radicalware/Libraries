#pragma once

#include<chrono>

#include "xvector.h"
#include "xstring.h"
#include "Macros.h"
#include "xmap.h"
#include "Date.h"
#include "Stat.h"
#include <deque>
#include <deque>

#if defined(_WIN32)
#    if defined(TStats_EXPORTS)
#        define TSTATS_API __declspec(dllexport)
#    else
#        define TSTATS_API __declspec(dllimport)
#    endif
#else
#    define TSTATS_API
#endif

/*
*|| Copyright[2026][Joel Leagues aka Scourge]
*|| https://GitHub.com/Radicalware
*|| Scourge /at\ protonmail /dot\ com
*|| www.Radicalware.net
*|| https://www.youtube.com/channel/UCivwmYxoOdDT3GmDnD0CfQA/playlists
*||
*|| Licensed under the Apache License, Version 2.0 (the "License");
*|| you may not use this file except in compliance with the License.
*|| You may obtain a copy of the License at
*||
*|| http ://www.apache.org/licenses/LICENSE-2.0
*||
*|| Unless required by applicable law or agreed to in writing, software
*|| distributed under the License is distributed on an "AS IS" BASIS,
*|| WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
*|| See the License for the specific language governing permissions and
*|| limitations under the License.
*/

namespace RA
{
    // Timeseries Based Stats
    // Suggested to NOT be used along side StatsCPU
    // This is the stronger alternative, StatsCPU is to debug StatsGPU
    class TSTATS_API TStats
    {
    private:
        // emplace back (newest) & pop front (oldest)
        xint MnMaxSize = 0;
        xp<std::deque<std::pair<xp<RA::Date>, double>>> MvDequePtr;
        xp<xmap<xp<RA::Date>, double>> MmMapPtr;
        xvector<xp<RA::Stat>> MvStats;
        xmap<RA::EStatOpt, xp<RA::Stat>> MmStats;
    public:
        TStats(xint FnMaxSize, xvector<RA::EStatOpt> FvOptions);
        void AddNewValue(const xp<RA::Date> FoDatePtr, const double FnValue);

        auto GetNewestPair() const { return MvDequePtr->back(); }
        auto GetOldestPair() const { return MvDequePtr->front(); }

        auto GetNewestValue() const { return MvDequePtr->back().second; }
        auto GetOldestValue() const { return MvDequePtr->front().second; }

        auto GetNewestDate() const { return MvDequePtr->back().first; }
        auto GetOldestDate() const { return MvDequePtr->front().first; }
        
        double operator[](const xp<RA::Date>& FoDatePtr){ return (*MmMapPtr)[FoDatePtr]; }

        auto GetAVG() const { return MmStats.Key(RA::EStatOpt::AVG).MoStat.GetValue(); }
        auto GetZEA() const { return MmStats.Key(RA::EStatOpt::ZEA).MoStat.GetValue(); }
        auto GetOmaha() const { return MmStats.Key(RA::EStatOpt::Omaha).MoStat.GetValue(); }
        auto GetRSI() const { return MmStats.Key(RA::EStatOpt::RSI).MoStat.GetValue(); }
        auto GetSTOCH() const { return MmStats.Key(RA::EStatOpt::STOCH).MoStat.GetValue(); }
        auto GetNormals() const { return MmStats.Key(RA::EStatOpt::Normals).MoStat.GetValue(); }
        auto GetMAD() const { return MmStats.Key(RA::EStatOpt::MAD).MoStat.GetValue(); }
        auto GetSD() const { return MmStats.Key(RA::EStatOpt::SD).MoStat.GetValue(); }
        auto GetZScore() const { return MmStats.Key(RA::EStatOpt::ZScore).MoStat.GetValue(); }
    };
}

