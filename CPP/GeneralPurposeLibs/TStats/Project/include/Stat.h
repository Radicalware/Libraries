#pragma once

#include "Macros.h"
#include "Date.h"
#include <deque>


namespace RA
{
    // Note: don't use TStats with Stats together (they solve the same thing in different ways)
    enum class EStatOpt : int
    {
        NONE,
        AVG,     // Average
        ZEA,     // Zero-Lag Exp. Avg
        Omaha,   // Omaha High-Low Poker
        RSI,     // Relative Strength Index
        STOCH,   // Stochastic
        Normals, // Normals
        MAD,     // Mean Absolute Deviation
        SD,      // Standard Deviation
        ZScore,  // Z-Score
    };
}

namespace RA
{
    class Stat
    {
    public:
        Stat(
            const RA::EStatOpt FeOpt,
            const xp<std::deque<std::pair<xp<RA::Date>, double>>>& FvDequePtr,
            const xp<xmap<xp<RA::Date>, double>>& FvMapPtr
        );
        virtual void Update() = 0;

    protected:
        const RA::EStatOpt MeStat = RA::EStatOpt::NONE;
    public:
        class Wrap
        {
        public:
            Wrap(
            const xp<std::deque<std::pair<xp<RA::Date>, double>>> FvDequePtr,
            const xp<xmap<xp<RA::Date>, double>> FvMapPtr);

        private:
            xp<std::deque<std::pair<xp<RA::Date>, double>>> MvDequePtr;
            xp<xmap<xp<RA::Date>, double>> MmMapPtr;
        public:
            const auto& GetLast()      const { return MvDequePtr->back(); }
            const auto& GetDate()  const { return MvDequePtr->back().first; }
            const auto& GetValue() const { return MvDequePtr->back().second; }

            const auto& GetDeque() const { return *MvDequePtr; }
                  auto& GetDeque()       { return *MvDequePtr; }

            const auto& GetMap()   const { return *MmMapPtr; }
                  auto& GetMap()         { return *MmMapPtr; }

        };

        const Wrap MoBase;
        Wrap MoStat;
    };
};