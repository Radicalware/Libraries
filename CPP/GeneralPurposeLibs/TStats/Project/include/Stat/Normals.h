#pragma once

#include "Stat.h"

namespace RA
{
    class StatNormals : public Stat
    {
    public:
        using Stat::Stat;
    public:
        void Update() override;
    };
}
