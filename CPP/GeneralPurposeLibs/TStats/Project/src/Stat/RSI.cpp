#include "Stat/RSI.h"

namespace RA
{
    void StatRSI::Update()
    {
        const auto& Values = MoBase.GetDeque();
        double Gains  = 0.0;
        double Losses = 0.0;
        if(MbStarted == false){
            MbStarted = true;
            MnOldValue = Values.front().second;
        }
        for (auto Index = 0; Index < Values.size(); ++Index)
        {
            const auto LnOldVal = (Index == 0) ? MnOldValue : Values[Index - 1].second;
            const auto Change = Values[Index].second - LnOldVal;
            if (Change > 0.0)
                Gains += Change;
            else
                Losses -= Change;
        }
        const auto Changes = Values.size() - 1;
        const auto Result = Changes == 0 ? 50.0
            : Losses == 0.0 ? (Gains == 0.0 ? 50.0 : 100.0)
            : 100.0 - 100.0 / (1.0 + Gains / Losses);
        MoStat.GetDeque().push_back(std::make_pair(MoBase.GetDate(), Result));
        MoStat.GetMap()[MoBase.GetDate()] = Result;
        MnOldValue = Values.front().second;
    }
}
