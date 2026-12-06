#include "Stat/ZEA.h"
#include <algorithm>

namespace RA
{
    void StatZEA::Update()
    {
        const auto& Values = MoBase.GetDeque();
        const auto Period = Values.size();
        const auto Lag = (Period - 1) / 2;
        const auto LagIndex = Values.size() - 1 - std::min(Lag, Values.size() - 1);
        const auto Adjusted = Values.back().second + (Values.back().second - Values[LagIndex].second);
        const auto Alpha = 2.0 / (Period + 1.0);
        const auto Result = MoStat.GetDeque().empty()
            ? Adjusted
            : Alpha * Adjusted + (1.0 - Alpha) * MoStat.GetValue();
        MoStat.GetDeque().push_back(std::make_pair(MoBase.GetDate(), Result));
        MoStat.GetMap()[MoBase.GetDate()] = Result;
    }
}
