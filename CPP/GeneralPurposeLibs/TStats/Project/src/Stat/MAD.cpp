#include "Stat/MAD.h"
#include <cmath>

namespace RA
{
    void StatMAD::Update()
    {
        const auto& Values = MoBase.GetDeque();
        double Sum = 0.0;
        for (const auto& Pair : Values)
            Sum += Pair.second;
        const auto Mean = Sum / Values.size();
        double SumAbsolute = 0.0;
        for (const auto& Pair : Values)
            SumAbsolute += std::abs(Pair.second - Mean);
        const auto Result = SumAbsolute / Values.size();
        MoStat.GetDeque().push_back(std::make_pair(MoBase.GetDate(), Result));
        MoStat.GetMap()[MoBase.GetDate()] = Result;
    }
}
