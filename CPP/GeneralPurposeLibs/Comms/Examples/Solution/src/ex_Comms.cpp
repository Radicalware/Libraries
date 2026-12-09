// Copyright[2026][Joel Leagues aka Scourge] under the Apache V2 Licence

#include "Comms.h"

#include "Macros.h"
#include <map>
#include "Timer.h"

using std::cout;
using std::endl;

#define PrintTime(__Notation__) cout << "TIME: " __Notation__ " @ " << LoTimer.GetElapsedTime() << endl;

void Test()
{
    Begin();

	auto LoComm = RA::Comms();
	auto LoResult = LoComm.Get(
		"https://httpbin.org/get",
		{ {"Accept", "application/json"} });
	cout << "Result: " << LoResult.MnStatusCode << endl;
	cout << "Body: "   << LoResult.MsBody << endl;

    Rescue();
}

int main() 
{
    auto LoTimer = RA::Timer();
    PrintTime("Start");
    Nexus<>::Start(); PrintTime("Nexus Started");
    Begin();

    Test();

    RescuePrint();
    Nexus<>::Shutdown();
    cout << "End" << endl;
    return 0;
}
