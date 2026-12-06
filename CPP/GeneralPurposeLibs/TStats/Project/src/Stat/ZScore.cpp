#include "Stat/ZScore.h"
#include <cmath>

namespace RA
{
    void StatZScore::Update()
    {
        const auto& Values = MoBase.GetDeque();

        if (Values.empty())
            return;

        auto Sum = 0.0;
        for (const auto& Pair : Values)
            Sum += Pair.second;

        const auto Mean = Sum / static_cast<double>(Values.size());

        auto SumSquared = 0.0;
        for (const auto& Pair : Values)
        {
            const auto Difference = Pair.second - Mean;
            SumSquared += Difference * Difference;
        }

        const auto MnVariance = SumSquared / static_cast<double>(Values.size());

        const auto MnSD = std::sqrt(MnVariance);

        auto MnZScore = 0.0;
        if (MnSD != 0.0)
            MnZScore = (MoBase.GetValue() - Mean) / MnSD;

        MoStat.GetDeque().push_back(std::make_pair(MoBase.GetDate(), MnZScore));

        MoStat.GetMap()[MoBase.GetDate()] = MnZScore;
    }
}
