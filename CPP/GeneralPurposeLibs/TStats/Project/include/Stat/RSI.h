#pragma once

#include "Stat.h"

namespace RA
{
    class StatRSI : public Stat
    {
    public:
        using Stat::Stat;
    public:
        void Update() override;
        double MnOldValue = 0;
        bool MbStarted = false;
    };
}
