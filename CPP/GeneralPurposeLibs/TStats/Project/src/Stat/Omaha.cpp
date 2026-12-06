#include "Stat/Omaha.h"
#include <algorithm>
#include "Macros.h"

namespace RA
{
    void StatOmaha::Update()
    {
        const auto& Values = MoBase.GetDeque();
        auto Low = Values.front().second;
        auto High = Low;
        for (const auto& Pair : Values)
        {
            Low = std::min(Low, Pair.second);
            High = std::max(High, Pair.second);
        }
        const auto Result = RA::ChangePercent(High, Low);
        MoStat.GetDeque().push_back(std::make_pair(MoBase.GetDate(), Result));
        MoStat.GetMap()[MoBase.GetDate()] = Result;
    }
}
