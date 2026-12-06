#include "Stat/Normals.h"
#include <cmath>

namespace RA
{
    void StatNormals::Update()
    {
        const auto& Values = MoBase.GetDeque();
        double Sum = 0.0;
        for (const auto& Pair : Values)
            Sum += Pair.second;
        const auto Mean = Sum / Values.size();
        double SumSquared = 0.0;
        for (const auto& Pair : Values)
        {
            const auto Difference = Pair.second - Mean;
            SumSquared += Difference * Difference;
        }
        const auto Deviation = std::sqrt(SumSquared / Values.size());
        const auto Result = Deviation == 0.0 ? 0.0 : (Values.back().second - Mean) / Deviation;
        MoStat.GetDeque().push_back(std::make_pair(MoBase.GetDate(), Result));
        MoStat.GetMap()[MoBase.GetDate()] = Result;
    }
}
