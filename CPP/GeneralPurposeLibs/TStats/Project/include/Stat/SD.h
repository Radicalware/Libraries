#pragma once

#include "Stat.h"

namespace RA
{
    class StatSD : public Stat
    {
    public:
        using Stat::Stat;
    public:
        void Update() override;
    };
}
