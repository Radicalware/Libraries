// Copyright[2026][Joel Leagues aka Scourge] under the Apache V2 Licence

#include <iostream>

#include "TStats.h"
#include "Nexus.h"

using std::cout;
using std::endl;


int BasicTest()
{
    auto LvVaues = xvector<double>{
        1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0, 9.0, 10.0
    };

    auto LoTStats = RA::TStats(5, xvector{
        RA::EStatOpt::AVG,
        RA::EStatOpt::ZEA,
        RA::EStatOpt::Omaha,
        RA::EStatOpt::RSI,
        RA::EStatOpt::STOCH,
        RA::EStatOpt::Normals,
        RA::EStatOpt::MAD,
        RA::EStatOpt::SD
        });


    auto LoDate = RA::Date(RA::ETimeZone::UTC).ZeroOutHourMinSec().AdjDay(-LvVaues.Size());

    for (auto& Value : LvVaues)
    {
        LoTStats.AddNewValue(MKP<RA::Date>(LoDate.AdjDay(1)), Value);
        cout << endl;
        cout << "Newest Value: " << LoTStats.GetNewestValue() << endl;
        cout << "Oldest Value: " << LoTStats.GetOldestValue() << endl;
        cout << " - AVG:       " << LoTStats.GetAVG() << endl;
        cout << " - ZEA:       " << LoTStats.GetZEA() << endl;
        cout << " - Omaha:     " << LoTStats.GetOmaha() << endl;
        cout << " - RSI:       " << LoTStats.GetRSI() << endl;
        cout << " - STOCH:     " << LoTStats.GetSTOCH() << endl;
        cout << " - Normals:   " << LoTStats.GetNormals() << endl;
        cout << " - MAD:       " << LoTStats.GetMAD() << endl;
        cout << " - SD:        " << LoTStats.GetSD() << endl;
    }

    return Nexus<>::Shutdown();
}


int TestZScore()
{
    auto LvVaues = xvector<double>();
    auto LnCursor = 1.0;
    for (xint i = 0; i < 10; i += 1)
    {
        LnCursor *= 2.0;
        LvVaues << LnCursor;
    }

    auto LnBackwards = 1.0;
    for (xint i = 0; i < 9; i += 1)
    {
        LnBackwards *= 2.0;
        LnCursor -= LnBackwards;
        LvVaues << LnCursor;
    }


    auto LoTStats = RA::TStats(10, xvector{ RA::EStatOpt::ZScore });
    auto LoDate = RA::Date(RA::ETimeZone::UTC).ZeroOutHourMinSec().AdjDay(-LvVaues.Size());
    for (auto& Value : LvVaues)
    {
        LoTStats.AddNewValue(MKP<RA::Date>(LoDate.AdjDay(1)), Value);
        cout << endl;
        cout << "Newest Value: " << LoTStats.GetNewestValue() << endl;
        //cout << "Oldest Value: " << LoTStats.GetOldestValue() << endl;
        cout << " - SD:        " << LoTStats.GetZScore() << endl;
    }
    return Nexus<>::Shutdown();
}


int main(int argc, char** argv)
{
    Begin();
    Nexus<>::Start();

    return TestZScore();

    FinalRescue();
    return Nexus<>::Shutdown();
}
