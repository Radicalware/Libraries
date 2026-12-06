#pragma once

#include "Stat.h"

namespace RA
{
    class StatZEA : public Stat
    {
    public:
        using Stat::Stat;
    public:
        void Update() override;
    };
}
