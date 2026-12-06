#include "Stat/STOCH.h"
#include <algorithm>

namespace RA
{
    void StatSTOCH::Update()
    {
        const auto& Values = MoBase.GetDeque();
        const auto LnEnd = Values.back().second;
        auto Low  = LnEnd;
        auto High = LnEnd;
        for (const auto& Pair : Values)
        {
            Low  = std::min(Low, Pair.second);
            High = std::max(High, Pair.second);
        }
        const auto Result = High == Low ? 0.0 : 100.0 * (LnEnd - Low) / (High - Low);
        MoStat.GetDeque().push_back(std::make_pair(MoBase.GetDate(), Result));
        MoStat.GetMap()[MoBase.GetDate()] = Result;
    }
}
