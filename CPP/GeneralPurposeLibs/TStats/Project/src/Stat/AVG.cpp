#include "Stat/AVG.h"
#include "Memory.h"

namespace RA
{
    void StatAVG::Update()
    {
        double LnSum = 0.0;
        for (const auto& Pair : MoBase.GetDeque())
            LnSum += Pair.second;
        const auto LnAvg = LnSum / MoBase.GetDeque().size();
        MoStat.GetDeque().push_back(std::make_pair(MoBase.GetLast().first, LnAvg));
        MoStat.GetMap()[MoBase.GetLast().first] = LnAvg;
    }
}