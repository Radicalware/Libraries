#pragma once

#include "Stat.h"

namespace RA
{
    class StatMAD : public Stat
    {
    public:
        using Stat::Stat;
    public:
        void Update() override;
    };
}
