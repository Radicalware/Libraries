#pragma once

#include "Stat.h"

namespace RA
{
    class StatAVG : public Stat
    {
    public:
        using Stat::Stat;
    public:
        virtual void Update();
    };
};
