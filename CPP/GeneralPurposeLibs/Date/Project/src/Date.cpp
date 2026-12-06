#include "Date.h"
#include <ctime>
#include <stdlib.h>
#include <ctime>
#include <chrono>
#include <sstream>


// std::tm starts at 1, not 0, so use None
const xvector<RA::EMonth> RA::SvMonths{
    RA::EMonth::None,
    RA::EMonth::Jan,
    RA::EMonth::Feb,
    RA::EMonth::Mar,
    RA::EMonth::Apr,
    RA::EMonth::May,
    RA::EMonth::Jun,
    RA::EMonth::Jul,
    RA::EMonth::Aug,
    RA::EMonth::Sep,
    RA::EMonth::Oct,
    RA::EMonth::Nov,
    RA::EMonth::Dec
};

const xvector<RA::EDay> RA::SvDays{
    RA::EDay::None,
    RA::EDay::Sun,
    RA::EDay::Mon,
    RA::EDay::Tue,
    RA::EDay::Wed,
    RA::EDay::Thr,
    RA::EDay::Fri,
    RA::EDay::Sat
};

const xmap<RA::EMonth, xstring> RA::SmMonthToStr{
    { RA::EMonth::Jan, "Jan" },
    { RA::EMonth::Feb, "Feb" },
    { RA::EMonth::Mar, "Mar" },
    { RA::EMonth::Apr, "Apr" },
    { RA::EMonth::May, "May" },
    { RA::EMonth::Jun, "Jun" },
    { RA::EMonth::Jul, "Jul" },
    { RA::EMonth::Aug, "Aug" },
    { RA::EMonth::Sep, "Sep" },
    { RA::EMonth::Oct, "Oct" },
    { RA::EMonth::Nov, "Nov" },
    { RA::EMonth::Dec, "Dec" },
};

const xmap<RA::EMonth, xstring> RA::SmLongMonthToStr{
    { RA::EMonth::Jan,   "January" },
    { RA::EMonth::Feb,  "February" },
    { RA::EMonth::Mar,     "March" },
    { RA::EMonth::Apr,     "April" },
    { RA::EMonth::May,       "May" },
    { RA::EMonth::Jun,      "June" },
    { RA::EMonth::Jul,      "July" },
    { RA::EMonth::Aug,    "August" },
    { RA::EMonth::Sep, "September" },
    { RA::EMonth::Oct,   "October" },
    { RA::EMonth::Nov,  "November" },
    { RA::EMonth::Dec,  "December" },
};

const xmap<RA::EDay, xstring> RA::SmDayToStr{
    { RA::EDay::Sun, "Sun" },
    { RA::EDay::Mon, "Mon" },
    { RA::EDay::Tue, "Tue" },
    { RA::EDay::Wed, "Wed" },
    { RA::EDay::Thr, "Thr" },
    { RA::EDay::Fri, "Fri" },
    { RA::EDay::Sat, "Sat" },
};

const xmap<RA::EDay, xstring> RA::SmLongDayToStr{
    { RA::EDay::Sun,    "Sunday" },
    { RA::EDay::Mon,    "Monday" },
    { RA::EDay::Tue,   "Tuesday" },
    { RA::EDay::Wed, "Wednesday" },
    { RA::EDay::Thr,  "Thursday" },
    { RA::EDay::Fri,    "Friday" },
    { RA::EDay::Sat,  "Saturday" },
};

EXI std::ostream& RA::operator<<(std::ostream& out, const RA::Date::Format& obj)
{
    out << 
        "Year:    " << obj.GetYear() << '\n' << 
        "Month:   " << obj.GetMonth() << '\n' << 
        "Day:     " << obj.GetDay() << '\n' << 
        "Hour:    " << obj.GetHour() << '\n' << 
        "Min:     " << obj.GetMin() << '\n' << 
        "Sec:     " << obj.GetSec() << '\n' <<
        "Weekday: " << RA::SmDayToStr.Key(RA::SvDays.At(obj.GetWeekDay())) << '\n' <<
        "Yearday: " << obj.GetYearDay() << '\n' <<
        "DST Set: " << obj.GetDaylightSavingsTimeFlag() << '\n';
    return out;
}

void RA::Date::Clear()
{
    MsStrPtr = nullptr;
    MoFormatPtr = nullptr;
}

RA::Date& RA::Date::UpdateAll()
{
    if (MsStrPtr)
    {
        MsStrPtr = nullptr;
        RetStr();
    }
    else if (SbAutoCreateString)
        RetStr();

    if(MoFormatPtr)
    {
        MoFormatPtr = nullptr;
        RetFormat();
    }
    else if (SbAutoFormat)
        RetFormat();

    return The;
}

RA::Date& RA::Date::UpdateStr()
{
    if (MsStrPtr)
    {
        MsStrPtr = nullptr;
        RetStr();
    }
    else if (SbAutoCreateString)
        RetStr();

    return The;
}

RA::Date& RA::Date::CreateStr()
{
    RetStr();
    return The;
}

RA::Date& RA::Date::CreateAll(const RA::ETimeFormat FeFormat)
{
    if (FeFormat != RA::ETimeFormat::None)
        MeStrFormat = FeFormat;
    RetStr();
    RetFormat();
    return The;
}

void RA::Date::AutoCreateAll()
{
    MeStrFormat = SeDefaultStrFormat;
    if (SbAutoCreateString)
        RetStr();
    if (SbAutoFormat)
        RetFormat();
}

RA::Date::~Date()
{
    Clear();
}

RA::Date::Date():
    MnEpochTime(0),
    MeZone(ETimeZone::UTC)
{}

bool RA::Date::IsNull() const { return MnEpochTime == 0; }

bool RA::Date::operator!() const { return MnEpochTime == 0; }

RA::Date::operator bool() const { return MnEpochTime != 0; }

void RA::Date::ResolveZone()
{
    if (MeZone == ETimeZone::LOC)
    {
        RA::Date::ConfigureZoneOffsetMap();
        MeZone = RA::Date::GetLocalETimeZone();
        return;
    }
    // Generic zones resolve to their concrete Standard/Daylight zone
    switch (MeZone)
    {
    case(ETimeZone::ET): case(ETimeZone::CT): case(ETimeZone::MT): case(ETimeZone::PT):
        RA::Date::ConfigureZoneOffsetMap();
        break;
    default:
        return;
    }
    switch (MeZone)
    {
    case(ETimeZone::ET): MeZone = (SbLocalIsDST) ? ETimeZone::EDT : ETimeZone::EST; break;
    case(ETimeZone::CT): MeZone = (SbLocalIsDST) ? ETimeZone::CDT : ETimeZone::CT;  break; // "CST" collides with a macro; CT is Central Standard
    case(ETimeZone::MT): MeZone = (SbLocalIsDST) ? ETimeZone::MDT : ETimeZone::MST; break;
    case(ETimeZone::PT): MeZone = (SbLocalIsDST) ? ETimeZone::PDT : ETimeZone::PST; break;
    default: break;
    }
}

RA::Date::Date(ETimeZone FeEZone)
{
    MeZone = FeEZone;
    ResolveZone();
    MnEpochTime = std::chrono::system_clock::to_time_t(std::chrono::system_clock::now());
    MnEpochTime += GetSecondsOffset();
    AutoCreateAll();
}

RA::Date::Date(ETimeZone FeEZone, xint FnEpochTime)
{
    MeZone = FeEZone;
    ResolveZone();
    if (FnEpochTime > 9999999999)
        FnEpochTime /= 1000;

    if (!FnEpochTime)
    {
        const long long int LnOffset = GetSecondsOffset();
        MnEpochTime = std::chrono::system_clock::to_time_t(std::chrono::system_clock::now()) + (LnOffset);
    }
    else
        MnEpochTime = std::time_t(FnEpochTime);
    MoFormatPtr = nullptr;
    AutoCreateAll();
}

RA::Date::Date(ETimeZone FeEZone, ChronoMilliseconds FnChronoTime)
{
    MeZone = FeEZone;
    ResolveZone();
    const long long LnMsEZone = GetSecondsOffset() * 1000;
    auto tp = std::chrono::system_clock::time_point(FnChronoTime);
    auto ms = std::chrono::duration_cast<std::chrono::milliseconds>(tp.time_since_epoch()).count();
    MnEpochTime = ms + LnMsEZone;
    MoFormatPtr = nullptr;
    AutoCreateAll();
}

RA::Date::Date(ETimeZone FeEZone, ChronoSeconds FnChronoTime)
{
    MeZone = FeEZone;
    ResolveZone();
    const long long LnMsEZone = GetSecondsOffset() * 1000;
    // Convert chrono::seconds ΓåÆ integer milliseconds since epoch
    auto tp = std::chrono::system_clock::time_point(FnChronoTime);
    auto ms = std::chrono::duration_cast<std::chrono::seconds>(tp.time_since_epoch()).count();
    MnEpochTime = ms + LnMsEZone;
    MoFormatPtr = nullptr;
    AutoCreateAll();
}


// Format: "2021-06-23 20:00:00"
RA::Date::Date(ETimeZone FeEZone, const xstring& FsDateTime, const bool FbYYYYMMDD)
{
    MeZone = FeEZone;
    ResolveZone();

    xvector<int> FvnDigits;
    if (FsDateTime.Match(SoRe2RegexFullUTC))
    {
        FvnDigits = FsDateTime.Search(SoStdRegexFullUTC).ForEach<int>([](const xstring& Item) { return Item.ToInt(); });
        if (FeEZone != ETimeZone::UTC)
            ThrowIt("Time Zone Must be UTC for Full UTC Format");
    }
    else
    {
        FvnDigits = (FsDateTime.Match(SoRe2RegexFull))
            ? FsDateTime.Search(SoStdRegexFull).ForEach<int>([](const xstring& Item) { return Item.ToInt(); })
            : FsDateTime.Search(SoStdRegexHalf).ForEach<int>([](const xstring& Item) { return Item.ToInt(); }) + xvector<int>{0, 0, 0};
    }

    if(FbYYYYMMDD)
        SetDateTime(FvnDigits[0], FvnDigits[1], FvnDigits[2], FvnDigits[3], FvnDigits[4], FvnDigits[5]);
    else // MM DD YYYY > 2, 0, 1
        SetDateTime(FvnDigits[2], FvnDigits[0], FvnDigits[1], FvnDigits[3], FvnDigits[4], FvnDigits[5]);
    AutoCreateAll();
}

RA::Date::Date(ETimeZone FeZone, const Format& FoFormat)
{
    MeZone = FeZone;
    ResolveZone();
    const std::tm* LoTM = &FoFormat;
    MnEpochTime = _mkgmtime(const_cast<std::tm*>(LoTM));
    AutoCreateAll();
}

RA::Date::Date(ETimeZone FeZone, int FnYear, int FnMonth, int FnDay, int FnHour, int FnMin, int FnSecond)
{
    MeZone = FeZone;
    ResolveZone();
    SetDateTime(FnYear, FnMonth, FnDay, FnHour, FnMin, FnSecond);
    AutoCreateAll();
}

RA::Date::Date(ETimeZone FeZone, int FnYear, int FnMonth, int FnDay)
{
    MeZone = FeZone;
    ResolveZone();
    SetDateTime(FnYear, FnMonth, FnDay, 0, 0, 0);
    AutoCreateAll();
}

RA::Date::Date(ETimeZone FeZone, const Date& Other)
{
    MeZone = FeZone;
    ResolveZone();
    MnEpochTime = Other.GetEpochTime();
    if (MeZone != Other.MeZone)
        MnEpochTime += GetRelativeOffsetSeconds(Other.MeZone, MeZone);
    if (Other.BxFormatted())
        RetFormat();
    if (Other.BxHasString())
        RetStr();
    AutoCreateAll();
}

RA::Date::Date(ETimeZone FeZone, Date&& Other) noexcept
{
    The = std::move(Other);
    if (MeZone != FeZone)
    {
        const ETimeZone LeFrom = MeZone;
        MeZone = FeZone;
        ResolveZone();
        const bool LbHadFormat = MoFormatPtr != nullptr;
        const bool LbHadString = MsStrPtr != nullptr;
        MoFormatPtr = nullptr;
        MsStrPtr = nullptr;
        MnEpochTime += GetRelativeOffsetSeconds(LeFrom, MeZone);
        if (LbHadFormat)
            RetFormat();
        if (LbHadString)
            RetStr();
    }
    AutoCreateAll();
}

RA::Date::Date(const Date& Other)
{
    The = Other;
}

RA::Date::Date(Date&& Other) noexcept
{
    The = std::move(Other);
}

void RA::Date::operator=(const xint FnTime)
{
    The = RA::Date(MeZone, FnTime);
}

void RA::Date::operator=(const RA::Date::EpochTime FnTime)
{
    The = RA::Date(MeZone, static_cast<xint>(FnTime));
}

void RA::Date::operator=(const Date& Other)
{
    MeZone = Other.MeZone;
    if (MeZone == Other.MeZone)
    {
        if (Other.MsStrPtr)
            MsStrPtr.Clone(Other.MsStrPtr);
        else
            MsStrPtr = nullptr;;
        if (Other.MoFormatPtr)
            MoFormatPtr.Clone(Other.MoFormatPtr);
        else
            MoFormatPtr = nullptr;

        MnEpochTime = Other.MnEpochTime;
        AutoCreateAll();
    }
    else
    {
        MoFormatPtr = nullptr;
        MsStrPtr = nullptr;
        MnEpochTime = Other.MnEpochTime + GetRelativeOffsetSeconds(Other.MeZone, MeZone);
        AutoCreateAll();
    }
}

void RA::Date::operator=(Date&& Other) noexcept
{
    MeZone = Other.MeZone;
    if (Other.MsStrPtr)
        MsStrPtr = std::move(Other.MsStrPtr);
    else
        MsStrPtr = nullptr;;
    if (Other.MoFormatPtr)
        MoFormatPtr = std::move(Other.MoFormatPtr);
    else
        MoFormatPtr = nullptr;

    MnEpochTime = Other.MnEpochTime;
    AutoCreateAll();
}

RA::Date RA::Date::Dup() const
{
    return Date(MeZone, The);
}

const xstring& RA::Date::RetDateStr()
{
    if (MsStrPtr && MeStrFormat == RA::ETimeFormat::Date)
        return *MsStrPtr;
    MeStrFormat = RA::ETimeFormat::Date;
    char buffer[32];
    RA::Date::Format Format = RetFormat();
    strftime(buffer, sizeof(buffer), "%Y-%m-%d", std::gmtime(&MnEpochTime));
    return MsStrPtr.New(xstring(buffer) + " (" + SmZoneToStr.at(MeZone) + ")");
}

const xstring& RA::Date::RetDateStrNZ()
{
    if (MsStrPtr && MeStrFormat == RA::ETimeFormat::DateNZ)
        return *MsStrPtr;
    MeStrFormat = RA::ETimeFormat::DateNZ;
    char buffer[32];
    RA::Date::Format Format = RetFormat();
    strftime(buffer, sizeof(buffer), "%Y-%m-%d", std::gmtime(&MnEpochTime));
    return MsStrPtr.New(buffer);
}

const xstring& RA::Date::RetDateTimeStr()
{
    if (MsStrPtr && MeStrFormat == RA::ETimeFormat::DateTime)
        return *MsStrPtr;
    MeStrFormat = RA::ETimeFormat::DateTime;
    char buffer[64];
    RA::Date::Format Format = RetFormat();
    strftime(buffer, sizeof(buffer), "%Y-%m-%d %H:%M:%S", std::gmtime(&MnEpochTime));
    return MsStrPtr.New(xstring(buffer) + " (" + SmZoneToStr.at(MeZone) + ")");
}

const xstring& RA::Date::RetDateTimeStrNZ()
{
    if (MsStrPtr && MeStrFormat == RA::ETimeFormat::DateTimeNZ)
        return *MsStrPtr;
    MeStrFormat = RA::ETimeFormat::DateTimeNZ;
    char buffer[64];
    RA::Date::Format Format = RetFormat();
    strftime(buffer, sizeof(buffer), "%Y-%m-%d %H:%M:%S", std::gmtime(&MnEpochTime));
    return MsStrPtr.New(buffer);
}
void RA::Date::SetAutoFormat(bool SbEnable){ SbAutoFormat = SbEnable; }

void RA::Date::SetAutoCreateStrings(bool SbEnable){ SbAutoCreateString = SbEnable; }

void RA::Date::SetDefaultStrFormat(RA::ETimeFormat FeFormat){ SeDefaultStrFormat = FeFormat; }

void RA::Date::SetUseDST(bool SbEnable){ SbUseDST = SbEnable; }

bool RA::Date::BxFuture()
{
    return The > RA::Date(RA::ETimeZone::LOC);
}

bool RA::Date::BxPast()
{
    return The < RA::Date(RA::ETimeZone::LOC);
}

bool RA::Date::BxWeekend() const
{
    Begin();
    return MoFormatPtr->GetEDay() == EDay::Sat || MoFormatPtr->GetEDay() == EDay::Sun;
    Rescue();
}

bool RA::Date::BxWeekend()
{
    Begin();
    return RetFormat().GetEDay() == EDay::Sat || RetFormat().GetEDay() == EDay::Sun;
    Rescue();
}

const xstring& RA::Date::RetWeekdayTimeStr()
{
    if (MsStrPtr && MeStrFormat == RA::ETimeFormat::Weekday)
        return *MsStrPtr;
    MeStrFormat = RA::ETimeFormat::Weekday;
    char buffer[128];
    auto LoFormat = RetFormat();

    constexpr const char* Months[] = {
        "none", "Jan","Feb","Mar","Apr","May","Jun",
        "Jul","Aug","Sep","Oct","Nov","Dec"
    };

    constexpr const char* Weekdays[] = {
        "none","Sun","Mon","Tue","Wed","Thr","Fri","Sat"
    };

    const xstring LsZonePattern = xstring("(%04d)-(%d|%s)-(%d|%s) (%02d:%02d:%02d) (") + SmZoneToStr.at(MeZone) + ")";

    snprintf(buffer,
        sizeof(buffer),
        LsZonePattern.c_str(),

        LoFormat.tm_year,

        LoFormat.tm_mon,
        Months[LoFormat.tm_mon],

        LoFormat.tm_mday,
        Weekdays[LoFormat.tm_wday],

        LoFormat.tm_hour,
        LoFormat.tm_min,
        LoFormat.tm_sec);

    return MsStrPtr.New(buffer);
}

const xstring& RA::Date::RetWeekdayTimeStrNZ()
{
    if (MsStrPtr && MeStrFormat == RA::ETimeFormat::WeekdayNZ)
        return *MsStrPtr;
    MeStrFormat = RA::ETimeFormat::WeekdayNZ;
    char buffer[128];
    auto LoFormat = RetFormat();

    constexpr const char* Months[] = {
        "none", "Jan","Feb","Mar","Apr","May","Jun",
        "Jul","Aug","Sep","Oct","Nov","Dec"
    };

    constexpr const char* Weekdays[] = {
        "none","Sun","Mon","Tue","Wed","Thr","Fri","Sat"
    };

    snprintf(buffer,
        sizeof(buffer),
        "(%04d)-(%d|%s)-(%d|%s) (%02d:%02d:%02d)",

        LoFormat.tm_year,

        LoFormat.tm_mon,
        Months[LoFormat.tm_mon],

        LoFormat.tm_mday,
        Weekdays[LoFormat.tm_wday],

        LoFormat.tm_hour,
        LoFormat.tm_min,
        LoFormat.tm_sec);

    return MsStrPtr.New(buffer);
}

const xstring& RA::Date::RetEpochTimeStr()
{
    if (MsStrPtr && MeStrFormat == RA::ETimeFormat::Epoch)
        return *MsStrPtr;
    MeStrFormat = RA::ETimeFormat::Epoch;
    char buffer[32];
    std::snprintf(buffer, sizeof(buffer), "%lld", static_cast<long long>(MnEpochTime));
    return MsStrPtr.New(xstring(buffer) + " (" + SmZoneToStr.at(MeZone) + ")");
}

const xstring& RA::Date::RetEpochTimeStrNZ()
{
    if (MsStrPtr && MeStrFormat == RA::ETimeFormat::EpochNZ)
        return *MsStrPtr;
    MeStrFormat = RA::ETimeFormat::EpochNZ;
    char buffer[32];
    std::snprintf(buffer, sizeof(buffer), "%lld", static_cast<long long>(MnEpochTime));
    return MsStrPtr.New(buffer);
}

const xstring& RA::Date::RetNumericTimeStr()
{
    if (MsStrPtr && MeStrFormat == RA::ETimeFormat::Numeric)
        return *MsStrPtr;
    MeStrFormat = RA::ETimeFormat::Numeric;
    char buffer[64];
    RA::Date::Format Format = RetFormat();
    strftime(buffer, sizeof(buffer), "%Y%m%d%H%M%S", std::gmtime(&MnEpochTime));
    return MsStrPtr.New(xstring(buffer) + " (" + SmZoneToStr.at(MeZone) + ")");
}

const xstring& RA::Date::RetNumericTimeStrNZ()
{
    if (MsStrPtr && MeStrFormat == RA::ETimeFormat::NumericNZ)
        return *MsStrPtr;
    MeStrFormat = RA::ETimeFormat::NumericNZ;
    char buffer[64];
    RA::Date::Format Format = RetFormat();
    strftime(buffer, sizeof(buffer), "%Y%m%d%H%M%S", std::gmtime(&MnEpochTime));
    return MsStrPtr.New(buffer);
}

const xstring& RA::Date::RetEpochTimeEvenMillisecondsStr()
{
    if (MsStrPtr && MeStrFormat == RA::ETimeFormat::EpochEvenMilliseconds)
        return *MsStrPtr;
    MeStrFormat = RA::ETimeFormat::EpochEvenMilliseconds;
    char buffer[32];
    long long secs = static_cast<long long>(MnEpochTime);
    std::snprintf(buffer, sizeof(buffer), "%lld0000 (%s)", secs, SmZoneToStr.at(MeZone).c_str());
    return MsStrPtr.New(buffer);
}

const xstring& RA::Date::RetEpochTimeEvenMillisecondsStrNZ()
{
    if (MsStrPtr && MeStrFormat == RA::ETimeFormat::EpochEvenMillisecondsNZ)
        return *MsStrPtr;
    MeStrFormat = RA::ETimeFormat::EpochEvenMillisecondsNZ;
    char buffer[32];
    long long secs = static_cast<long long>(MnEpochTime);
    std::snprintf(buffer, sizeof(buffer), "%lld0000", secs);
    return MsStrPtr.New(buffer);
}

RA::ETimeZone RA::Date::GetZone() const
{
    return MeZone;
}

const xstring& RA::Date::GetStr() const 
{ 
    if (!MsStrPtr) 
        ThrowIt("String Not Created"); 
    return *MsStrPtr; 
}

const xstring& RA::Date::RetStr(RA::ETimeFormat FeFormat)
{
    switch (FeFormat)
    {
    case RA::ETimeFormat::Date:
        return RetDateStr();
    case RA::ETimeFormat::DateNZ:
        return RetDateStrNZ();
    case RA::ETimeFormat::DateTime:
        return RetDateTimeStr();
    case RA::ETimeFormat::DateTimeNZ:
        return RetDateTimeStrNZ();
    case RA::ETimeFormat::Weekday:
        return RetWeekdayTimeStr();
    case RA::ETimeFormat::WeekdayNZ:
        return RetWeekdayTimeStrNZ();
    case RA::ETimeFormat::Epoch:
        return RetEpochTimeStr();
    case RA::ETimeFormat::EpochNZ:
        return RetEpochTimeStrNZ();
    case RA::ETimeFormat::Numeric:
        return RetNumericTimeStr();
    case RA::ETimeFormat::NumericNZ:
        return RetNumericTimeStrNZ();
    case RA::ETimeFormat::EpochEvenMilliseconds:
        return RetEpochTimeEvenMillisecondsStr();
    case RA::ETimeFormat::EpochEvenMillisecondsNZ:
        return RetEpochTimeEvenMillisecondsStrNZ();
    default:
        return RetStr(MeStrFormat);
    }
}

xstring RA::Date::RetStr(RA::ETimeFormat FeFormat) const
{
    if(MsStrPtr && MeStrFormat == FeFormat)
        return *MsStrPtr;
    auto LoCopy = The;
    return LoCopy.RetStr(FeFormat);
}

const xstring& RA::Date::NewStr(RA::ETimeFormat FeFormat)
{
    MsStrPtr = nullptr;
    return RetStr(FeFormat);
}

xstring RA::Date::NewStr(RA::ETimeFormat FeFormat) const
{
    auto LoCopy = The;
    return LoCopy.NewStr(FeFormat);
}

const RA::Date::Format& RA::Date::GetFormat() const 
{ 
    if (!MoFormatPtr) 
        ThrowIt("Format Not Created"); 
    return *MoFormatPtr; 
}

RA::Date::Format& RA::Date::RetFormat()
{
    if (MoFormatPtr)
        return *MoFormatPtr;

    SET(MoFormat, *static_cast<RA::Date::Format*>(std::gmtime(&MnEpochTime)));
    MoFormat.UpdateAfterMakeTime();
    return *MoFormatPtr;
}

bool RA::Date::BxFormatted() const { return MoFormatPtr != nullptr; }

bool RA::Date::BxHasString() const { return MsStrPtr != nullptr; }

int RA::Date::GetDaysInMonth(const int FnYear, const int FnMonth)
{
    switch (FnMonth)
    {
    case 1:
        return 31;
    case 2:
        if (RA::Date::BxLeapYear(FnYear))
            return 29;
        else
            return 28;
    case 3:
        return 31;
    case 4:
        return 30;
    case 5:
        return 31;
    case 6:
        return 30;
    case 7:
        return 31;
    case 8:
        return 31;
    case 9:
        return 30;
    case 10:
        return 31;
    case 11:
        return 30;
    case 12:
        return 31;
    default:
        throw "Invalid Month";
    }
}

int RA::Date::GetDaysInMonth()
{
    RA::Date::Format LoFormat = RetFormat();
    return RA::Date::GetDaysInMonth(LoFormat.tm_year, LoFormat.tm_mon);
}

void RA::Date::ClampDayToMonth()
{
    RA::Date::Format LoTime = RetFormat();
    int LoMaxDays = RA::Date::GetDaysInMonth(LoTime.tm_year, LoTime.tm_mon);
    if (LoTime.tm_mday > LoMaxDays)
        SetEpochTime(MnEpochTime + ((static_cast<RA::Date::EpochTime>(LoMaxDays) - LoTime.tm_mday) * 60 * 60 * 24));
}

bool RA::Date::BxLeapYear(int FnYear)
{
    if (((FnYear % 4 == 0) && (FnYear % 100 != 0)) || (FnYear % 400 == 0))
        return true;
    return false;
}

bool RA::Date::BxLeapYear()
{
    return RA::Date::BxLeapYear(RetFormat().tm_year);
}

bool RA::Date::BxEvenHour()
{
    const auto& Format = The.RetFormat();
    if (Format.tm_sec == 0 && Format.tm_min == 0)
        return true;
    return false;
}

bool RA::Date::BxEvenHour(const int FnRound)
{
    const auto& Format = The.RetFormat();
    if (Format.tm_sec == 0 && Format.tm_min == 0 && ((Format.tm_hour + 1) % FnRound) == 0)
        return true;
    return false;
}

RA::Date::EpochTime RA::Date::GetEpochTime() const {
    return MnEpochTime;
}

RA::Date::ChronoMilliseconds RA::Date::GetChronoMilliseconds() const
{
    return RA::Date::ChronoMilliseconds{
        std::chrono::milliseconds{ MnEpochTime }
    };
}

RA::Date::ChronoSeconds RA::Date::GetChronoSeconds() const
{
    return RA::Date::ChronoSeconds{
        std::chrono::seconds{ MnEpochTime }
    };
}

xint RA::Date::GetEpochTimeInt() const
{
    return static_cast<xint>(MnEpochTime);
}

int RA::Date::GetEpochTimeInt32() const
{
    return static_cast<int>(MnEpochTime);
}

xint RA::Date::GetEpochTimeInt64() const
{
    return static_cast<xint>(MnEpochTime);
}

void RA::Date::SetComputerEZone()
{
    if (SbEZoneCalculated)
        return;
    SbEZoneCalculated = true;

    long LocalOffset = 0;
    long UTCOffset = 0;
    {
        std::time_t current_time;
        std::time(&current_time);
        struct std::tm* timeinfo = std::localtime(&current_time);
        LocalOffset = timeinfo->tm_hour;
        SbLocalIsDST = timeinfo->tm_isdst > 0;
    }
    {
        std::time_t current_time;
        std::time(&current_time);
        struct std::tm* timeinfo = std::gmtime(&current_time);
        UTCOffset = timeinfo->tm_hour;
    }
    SnLocalHoursOffset = (LocalOffset - UTCOffset);
    if (SnLocalHoursOffset > 12)
        SnLocalHoursOffset = (SnLocalHoursOffset - 24);

    SnLocalSecondsOffset = SnLocalHoursOffset * ESecondsIn::Hours;
}

int RA::Date::GetLocalOffsetFromUTC()
{
    return SnLocalHoursOffset;
}

void RA::Date::ConfigureZoneOffsetMap()
{
    if (SbZoneOffsetMapConfigured) // faster than calling .Size()
        return;
    SbZoneOffsetMapConfigured = true;
    RA::Date::SetComputerEZone(); // computes SnLocal* and SbLocalIsDST once
    for (const auto& LoPair : SmZoneToOffsetMinutes)
        SmZoneOffsetSeconds.AddPair(LoPair.first, LoPair.second * static_cast<int>(ESecondsIn::Minutes));
    // LOC holds the computer's true offset (only used at creation before being resolved)
    SmZoneOffsetSeconds.AddPair(ETimeZone::LOC, SnLocalSecondsOffset);

    // Generic North American zones (ET/CT/MT/PT) are DST-aware:
    // they track the current wall-clock of their region (daylight offset while DST is active)
    if (SbLocalIsDST)
    {
        SmZoneOffsetSeconds[ETimeZone::ET] = SmZoneOffsetSeconds.at(ETimeZone::EDT);
        SmZoneOffsetSeconds[ETimeZone::CT] = SmZoneOffsetSeconds.at(ETimeZone::CDT);
        SmZoneOffsetSeconds[ETimeZone::MT] = SmZoneOffsetSeconds.at(ETimeZone::MDT);
        SmZoneOffsetSeconds[ETimeZone::PT] = SmZoneOffsetSeconds.at(ETimeZone::PDT);
    }
}

int RA::Date::GetZoneOffsetSeconds(const ETimeZone FeEZone)
{
    if (!SmZoneOffsetSeconds.Has(FeEZone))
        ThrowIt("No Zone Set");
    return SmZoneOffsetSeconds.at(FeEZone);
}

int RA::Date::GetZoneOffsetMinutes(const ETimeZone FeEZone)
{
    return GetZoneOffsetSeconds(FeEZone) / static_cast<int>(ESecondsIn::Minutes);
}

int RA::Date::GetZoneOffsetHours(const ETimeZone FeEZone)
{
    return GetZoneOffsetSeconds(FeEZone) / static_cast<int>(ESecondsIn::Hours);
}

RA::ETimeZone RA::Date::GetLocalETimeZone()
{
    // Preference order when multiple zones share the local offset
    // (daylight zones first when DST is active, standard zones first otherwise)
    static const ETimeZone SvStandardOrder[] = {
        ETimeZone::UTC,
        ETimeZone::EST,  ETimeZone::CT,   ETimeZone::MST,  ETimeZone::PST,
        ETimeZone::AKST, ETimeZone::HST,  ETimeZone::AST,  ETimeZone::NST,
        ETimeZone::CET,  ETimeZone::EET,  ETimeZone::MSK,
        ETimeZone::IST,  ETimeZone::HKT,  ETimeZone::SGT,
        ETimeZone::JST,  ETimeZone::KST,
        ETimeZone::ACST, ETimeZone::AEST, ETimeZone::NZST
    };
    static const ETimeZone SvDaylightOrder[] = {
        ETimeZone::EDT,  ETimeZone::CDT,  ETimeZone::MDT,  ETimeZone::PDT,
        ETimeZone::AKDT, ETimeZone::ADT,  ETimeZone::NDT,
        ETimeZone::BST,  ETimeZone::CEST, ETimeZone::EEST,
        ETimeZone::ACDT, ETimeZone::AEDT, ETimeZone::NZDT
    };
    const int LnLocalSeconds = SmZoneOffsetSeconds.at(ETimeZone::LOC);
    if (SbLocalIsDST)
    {
        for (const ETimeZone LeZone : SvDaylightOrder)
        {
            if (SmZoneOffsetSeconds.at(LeZone) == LnLocalSeconds)
                return LeZone;
        }
    }
    for (const ETimeZone LeZone : SvStandardOrder)
    {
        if (SmZoneOffsetSeconds.at(LeZone) == LnLocalSeconds)
            return LeZone;
    }
    for (const ETimeZone LeZone : SvDaylightOrder)
    {
        if (SmZoneOffsetSeconds.at(LeZone) == LnLocalSeconds)
            return LeZone;
    }
    return ETimeZone::LOC; // no known zone matches; keep LOC as a fixed local offset
}

int RA::Date::ConvertOffsetToHours(ETimeZone FeEZone)
{
    if (FeEZone == ETimeZone::UTC)
        return GetRelativeOffsetHours(ETimeZone::LOC, ETimeZone::UTC);
    return GetRelativeOffsetHours(ETimeZone::UTC, FeEZone);
}

int RA::Date::GetRelativeOffsetSeconds(const ETimeZone FeFrom, const ETimeZone FeTo)
{
    if (FeFrom == FeTo)
        return 0;
    return GetZoneOffsetSeconds(FeTo) - GetZoneOffsetSeconds(FeFrom);
}


int RA::Date::GetRelativeOffsetHours(const ETimeZone FeFrom, const ETimeZone FeTo)
{
    if (FeFrom == FeTo)
        return 0;
    return GetZoneOffsetHours(FeTo) - GetZoneOffsetHours(FeFrom);
}

int RA::Date::GetSecondsOffset() const
{
    return GetZoneOffsetSeconds(MeZone);
}

int RA::Date::GetHoursOffset() const
{
    return GetZoneOffsetHours(MeZone);
}

int RA::Date::GetFlippedOffsetHours() const
{
    if (MeZone == ETimeZone::UTC)
        return GetRelativeOffsetHours(ETimeZone::UTC, ETimeZone::LOC);
    return GetRelativeOffsetHours(MeZone, ETimeZone::UTC);
}

int RA::Date::GetFlippedOffsetSeconds() const
{
    if (MeZone == ETimeZone::UTC)
        return GetRelativeOffsetSeconds(ETimeZone::UTC, ETimeZone::LOC);
    return GetRelativeOffsetSeconds(MeZone, ETimeZone::UTC);
}

RA::Date RA::Date::ToLocal() const {
    if (BxLOC())
        return The;
    return Date(ETimeZone::LOC, static_cast<xint>(MnEpochTime + GetRelativeOffsetSeconds(MeZone, ETimeZone::LOC)));
}

RA::Date RA::Date::ToUTC() const {
    if (MeZone == ETimeZone::UTC)
        return The;
    return Date(ETimeZone::UTC, static_cast<xint>(MnEpochTime + GetRelativeOffsetSeconds(MeZone, ETimeZone::UTC)));
}

void RA::Date::SetEpochTime(const RA::Date::EpochTime FnEpochTime)
{
    Clear();
    MnEpochTime = FnEpochTime;
}

void RA::Date::SetDateTime(int FnYear, int FnMonth, int FnDay, int FnHour, int FnMin, int FnSecond)
{
    Clear();
    int LoMaxDays = RA::Date::GetDaysInMonth(FnYear, FnMonth);
    auto& LoFormat = MoFormatPtr.New();
    LoFormat.tm_year = FnYear;
    LoFormat.tm_mon = FnMonth;
    LoFormat.tm_mday = FnDay;
    LoFormat.tm_hour = FnHour;
    LoFormat.tm_min = FnMin;
    LoFormat.tm_sec = FnSecond;
    LoFormat.tm_isdst = Cast<int>(SbUseDST);

    if (LoFormat.tm_mday > LoMaxDays)
        LoFormat.tm_mday = LoMaxDays;

    LoFormat.UpdateBeforeMakeTime();
    MnEpochTime = _mkgmtime(SCast<std::tm*>(&LoFormat));
    LoFormat.UpdateAfterMakeTime();
}

void RA::Date::SetDateTime()
{
    MsStrPtr = nullptr;
    GET(MoFormat);
    MoFormat.UpdateBeforeMakeTime();
    std::tm* LoTimePtr = &MoFormat;
    // never localtime to prevent double time conversion
    MnEpochTime = _mkgmtime(SCast<std::tm*>(LoTimePtr));
    MoFormat.UpdateAfterMakeTime();
    UpdateStr();
}

bool RA::Date::BxLOC() const { return MeZone == ETimeZone::LOC || (MeZone != ETimeZone::UTC && GetZoneOffsetSeconds(MeZone) == SnLocalSecondsOffset); }

bool RA::Date::BxUTC() const { return MeZone == ETimeZone::UTC; }

bool RA::Date::operator==(const Date& Other) const {
    if (MeZone == Other.MeZone)
        return MnEpochTime == Other.MnEpochTime;
    return (MnEpochTime) == (Other.MnEpochTime + GetRelativeOffsetSeconds(Other.MeZone, MeZone));
}
bool RA::Date::operator==(const xint FnTime) const {
    return The.GetEpochTime() == FnTime;
}
bool RA::Date::operator==(const Date::EpochTime FnTime) const {
    return The.GetEpochTime() == FnTime;
}

bool RA::Date::operator!=(const Date& Other) const {
    if (MeZone == Other.MeZone)
        return MnEpochTime != Other.MnEpochTime;
    return (MnEpochTime) != (Other.MnEpochTime + GetRelativeOffsetSeconds(Other.MeZone, MeZone));
}
bool RA::Date::operator>=(const Date& Other) const {
    if (MeZone == Other.MeZone)
        return MnEpochTime >= Other.MnEpochTime;
    return (MnEpochTime) >= (Other.MnEpochTime + GetRelativeOffsetSeconds(Other.MeZone, MeZone));
}
bool RA::Date::operator<=(const Date& Other) const {
    if (MeZone == Other.MeZone)
        return MnEpochTime <= Other.MnEpochTime;
    return (MnEpochTime) <= (Other.MnEpochTime + GetRelativeOffsetSeconds(Other.MeZone, MeZone));
}
bool RA::Date::operator>(const Date& Other) const {
    if (MeZone == Other.MeZone)
        return MnEpochTime > Other.MnEpochTime;
    return (MnEpochTime) > (Other.MnEpochTime + GetRelativeOffsetSeconds(Other.MeZone, MeZone));
}
bool RA::Date::operator<(const Date& Other) const {
    if (MeZone == Other.MeZone)
        return MnEpochTime < Other.MnEpochTime;
    return (MnEpochTime) < (Other.MnEpochTime + GetRelativeOffsetSeconds(Other.MeZone, MeZone));
}

RA::Date RA::Date::operator+(const xint FnSeconds) const {
    return Date(MeZone, Cast<xint>(MnEpochTime) + FnSeconds);
}
RA::Date RA::Date::operator-(const xint FnSeconds) const {
    return Date(MeZone, Cast<xint>(MnEpochTime) - FnSeconds);
}
RA::Date RA::Date::operator*(const xint FnFactor) const {
    return Date(MeZone, Cast<xint>(MnEpochTime) * FnFactor);
}
RA::Date RA::Date::operator/(const xint FnDivisor) const {
    return Date(MeZone, Cast<xint>(MnEpochTime) / FnDivisor);
}
xint RA::Date::operator-(const Date& Other) const {
    return Cast<xint>(MnEpochTime) - Cast<xint>(Other.MnEpochTime);
}

RA::Date& RA::Date::operator+=(const xint FnSeconds) {
    The = The + FnSeconds;
    return The;
}
RA::Date& RA::Date::operator-=(const xint FnSeconds) {
    The = The - FnSeconds;
    return The;
}
RA::Date& RA::Date::operator*=(const xint FnFactor) {
    The = The * FnFactor;
    return The;
}
RA::Date& RA::Date::operator/=(const xint FnDivisor) {
    The = The / FnDivisor;
    return The;
}
// ------------------------------------------------------
RA::Date& RA::Date::SetYear(int FnYear)
{
    if (FnYear < 1900)
        ThrowIt("Year must be >= 1900");
    RetFormat().tm_year = FnYear;
    SetDateTime();
    return The;
}

RA::Date& RA::Date::SetMonth(int FnMonth)
{
    RA::Clamp(FnMonth, 1, 12);
    RetFormat().tm_mon = FnMonth;
    SetDateTime();
    return The;
}

RA::Date& RA::Date::SetDay(int FnDay)
{
    RA::Clamp(FnDay, 1, GetDaysInMonth());
    RetFormat().tm_mday = FnDay;
    SetDateTime(); // will throw exception if day is out of range
    return The;
}

RA::Date& RA::Date::SetHour(int FnHour)
{
    RA::Clamp(FnHour, 0, 23);
    RetFormat().tm_hour = FnHour;
    SetDateTime();
    return The;
}

RA::Date& RA::Date::SetMin(int FnMin)
{
    MsStrPtr = nullptr;
    RA::Clamp(FnMin, 0, 59);
    RetFormat().tm_min = FnMin;
    SetDateTime();
    return The;
}

RA::Date& RA::Date::SetSecond(int FnSecond)
{
    MsStrPtr = nullptr;
    RA::Clamp(FnSecond, 0, 59);
    RetFormat().tm_sec = FnSecond;
    SetDateTime();
    return The;
}
// ------------------------------------------------------

RA::Date& RA::Date::AdjYear(int FnYear)
{
    RetFormat().tm_year += FnYear;
    SetDateTime();
    UpdateStr();
    return The;
}

RA::Date& RA::Date::AdjMonth(int FnMonth)
{
    RetFormat().tm_mon += FnMonth;
    SetDateTime();
    UpdateStr();
    return The;
}

RA::Date& RA::Date::AdjDay(int FnDay)
{
    MnEpochTime += (ESecondsIn::Days * FnDay);
    UpdateAll();
    return The;
}

RA::Date& RA::Date::AdjHour(int FnHour)
{
    MnEpochTime += (ESecondsIn::Hours * FnHour);
    UpdateAll();
    return The;
}

RA::Date& RA::Date::AdjMin(int FnMin)
{
    MnEpochTime += (ESecondsIn::Minutes * FnMin);
    UpdateAll();
    return The;
}

RA::Date& RA::Date::AdjSecond(int FnSecond)
{
    MnEpochTime += FnSecond;
    UpdateAll();
    return The;
}

namespace
{
    // Howard Hinnant civil-calendar algorithms (proleptic Gregorian)
    long long DaysFromCivil(int FnYear, int FnMonth, int FnDay)
    {
        FnYear -= FnMonth <= 2;
        const long long LnEra = (FnYear >= 0 ? FnYear : FnYear - 399) / 400;
        const unsigned LnYoe = static_cast<unsigned>(FnYear - LnEra * 400);
        const unsigned LnDoy = (153u * (FnMonth + (FnMonth > 2 ? -3 : 9)) + 2u) / 5u + FnDay - 1u;
        const unsigned LnDoe = LnYoe * 365u + LnYoe / 4u - LnYoe / 100u + LnDoy;
        return LnEra * 146097LL + static_cast<long long>(LnDoe) - 719468LL;
    }

    void CivilFromDays(long long FnDays, int& FnYear, int& FnMonth, int& FnDay)
    {
        FnDays += 719468LL;
        const long long LnEra = (FnDays >= 0 ? FnDays : FnDays - 146096) / 146097;
        const unsigned LnDoe = static_cast<unsigned>(FnDays - LnEra * 146097);
        const unsigned LnYoe = (LnDoe - LnDoe / 1460 + LnDoe / 36524 - LnDoe / 146096) / 365;
        const long long LnYear = static_cast<long long>(LnYoe) + LnEra * 400;
        const unsigned LnDoy = LnDoe - (365 * LnYoe + LnYoe / 4 - LnYoe / 100);
        const unsigned LnMp = (5 * LnDoy + 2) / 153;
        FnDay = static_cast<int>(LnDoy - (153 * LnMp + 2) / 5 + 1);
        FnMonth = static_cast<int>(LnMp < 10 ? LnMp + 3 : LnMp - 9);
        FnYear = static_cast<int>(LnYear + (FnMonth <= 2));
    }

    int WeekdayFromDays(const long long FnDays) // 0=Sun .. 6=Sat
    {
        return static_cast<int>(FnDays >= -4 ? (FnDays + 4) % 7 : (FnDays + 5) % 7 + 6);
    }

    // Day-of-month of the Nth given weekday (0=Sun..6=Sat) of the month
    int NthWeekdayOfMonth(const int FnYear, const int FnMonth, const int FnWeekday, const int FnNth)
    {
        const int LnFirstWd = WeekdayFromDays(DaysFromCivil(FnYear, FnMonth, 1));
        return 1 + ((FnWeekday - LnFirstWd + 7) % 7) + 7 * (FnNth - 1);
    }

    int LastMondayOfMay(const int FnYear)
    {
        const int LnWd31 = WeekdayFromDays(DaysFromCivil(FnYear, 5, 31));
        return 31 - ((LnWd31 - 1 + 7) % 7); // 1 = Monday
    }

    // Anonymous Gregorian algorithm; returns Easter Sunday as day index
    long long EasterSundayDays(const int FnYear)
    {
        const int a = FnYear % 19;
        const int b = FnYear / 100;
        const int c = FnYear % 100;
        const int d = b / 4;
        const int e = b % 4;
        const int f = (b + 8) / 25;
        const int g = (b - f + 1) / 3;
        const int h = (19 * a + b - d - g + 15) % 30;
        const int i = c / 4;
        const int k = c % 4;
        const int l = (32 + 2 * e + 2 * i - h - k) % 7;
        const int m = (a + 11 * h + 22 * l) / 451;
        const int LnMonth = (h + l - 7 * m + 114) / 31;
        const int LnDay = ((h + l - 7 * m + 114) % 31) + 1;
        return DaysFromCivil(FnYear, LnMonth, LnDay);
    }

    // Sat holidays observed the Friday before, Sun holidays the Monday after
    long long ObservedDays(const int FnYear, const int FnMonth, const int FnDay)
    {
        const long long LnDays = DaysFromCivil(FnYear, FnMonth, FnDay);
        const int LnWd = WeekdayFromDays(LnDays);
        if (LnWd == 6) return LnDays - 1;
        if (LnWd == 0) return LnDays + 1;
        return LnDays;
    }
}

bool RA::Date::BxUsMarketHoliday(const int FnYear, const int FnMonth, const int FnDay)
{
    if (FnYear == 2025 && FnMonth == 1 && FnDay == 9)
        return true; // Jimmy Carter's funeral (market closed)
    const long long LnDays = DaysFromCivil(FnYear, FnMonth, FnDay);

    // Fixed-date holidays (with Sat->Fri / Sun->Mon observation).
    // Jan 1st of next year observed on Dec 31st is checked via FnYear + 1.
    if (LnDays == ObservedDays(FnYear,     1,  1)) return true; // New Year's Day
    if (LnDays == ObservedDays(FnYear + 1, 1,  1)) return true; // New Year's observed Dec 31
    if (LnDays == ObservedDays(FnYear,     6, 19)) return true; // Juneteenth
    if (LnDays == ObservedDays(FnYear,     7,  4)) return true; // Independence Day
    if (LnDays == ObservedDays(FnYear,    12, 25)) return true; // Christmas Day

    // Floating holidays (always fall on weekdays)
    if (FnMonth == 1 && FnDay  == NthWeekdayOfMonth(FnYear,  1, 1, 3)) return true; // MLK Jr. Day
    if (FnMonth == 2 && FnDay  == NthWeekdayOfMonth(FnYear,  2, 1, 3)) return true; // Washington's Birthday
    if (FnMonth == 5 && FnDay  == LastMondayOfMay(FnYear))             return true; // Memorial Day
    if (FnMonth == 9 && FnDay  == NthWeekdayOfMonth(FnYear,  9, 1, 1)) return true; // Labor Day
    if (FnMonth == 11 && FnDay == NthWeekdayOfMonth(FnYear, 11, 4, 4)) return true; // Thanksgiving

    if (LnDays == EasterSundayDays(FnYear) - 2) return true; // Good Friday

    return false;
}

bool RA::Date::BxUsMarketHoliday() const
{
    const auto LoFormat = (BxFormatted()) ? GetFormat() : Dup().RetFormat();
    return BxUsMarketHoliday(LoFormat.tm_year, LoFormat.tm_mon, LoFormat.tm_mday);
}

bool RA::Date::BxUsMarketHoliday()
{
    const auto& LoFormat = RetFormat();
    return BxUsMarketHoliday(LoFormat.tm_year, LoFormat.tm_mon, LoFormat.tm_mday);
}

RA::Date& RA::Date::AdjBusinessDay(const int FnDay, const bool FbSkipHolidays)
{
    if (FnDay == 0)
        return The;

    const auto BxBusinessDay = [FbSkipHolidays](const long long FnDays) -> bool
    {
        const int LnWeekday = WeekdayFromDays(FnDays); // 0=Sun .. 6=Sat
        if (LnWeekday == 0 || LnWeekday == 6)
            return false;
        if (!FbSkipHolidays)
            return true;
        int LnYear = 0, LnMonth = 0, LnMDay = 0;
        CivilFromDays(FnDays, LnYear, LnMonth, LnMDay);
        return !RA::Date::BxUsMarketHoliday(LnYear, LnMonth, LnMDay);
    };

    const int LnStep = (FnDay > 0) ? 1 : -1;
    const long long LnEpochSeconds = static_cast<long long>(MnEpochTime);
    const long long LnStartDays =
        (LnEpochSeconds >= 0 ? LnEpochSeconds : LnEpochSeconds - 86399) / 86400;

    long long LnCursor = LnStartDays;
    int LnRemainingDays = (FnDay > 0) ? FnDay : -FnDay;

    // If starting on a non-business day, the snap to the nearest business day
    // IS the 1st business day of movement, so it consumes one unit of FnDay.
    if (!BxBusinessDay(LnCursor))
    {
        do { LnCursor += LnStep; } while (!BxBusinessDay(LnCursor));
        --LnRemainingDays;
    }

    while (LnRemainingDays > 0)
    {
        do { LnCursor += LnStep; } while (!BxBusinessDay(LnCursor));
        --LnRemainingDays;
    }

    MnEpochTime += (ESecondsIn::Days * (LnCursor - LnStartDays));
    UpdateAll();
    return The;
}

RA::Date RA::Date::ToYear(const int FnYear) const { return The.Dup().AdjYear(FnYear); }

RA::Date RA::Date::ToMonth(const int FnMonth) const { return The.Dup().AdjMonth(FnMonth); }

RA::Date RA::Date::ToDay(const int FnDay) const { return The.Dup().AdjDay(FnDay); }

RA::Date RA::Date::ToHour(const int FnHour) const { return The.Dup().AdjHour(FnHour); }

RA::Date RA::Date::ToMin(const int FnMin) const { return The.Dup().AdjMin(FnMin); }

RA::Date RA::Date::ToSecond(const int FnSecond) const { return The.Dup().AdjSecond(FnSecond); }

RA::Date RA::Date::ToBusinessDay(const int FnDay, const bool FbSkipHolidays) const { return The.Dup().AdjBusinessDay(FnDay, FbSkipHolidays); }

RA::Date& RA::Date::AdjNearestBusinessDay(const int FnDirection)
{
    if (FnDirection == 0)
        return The;

    const auto LbHoliday = BxUsMarketHoliday();
    if (LbHoliday && FnDirection > 0)
        return AdjBusinessDay(FnDirection + 1);
    else if (LbHoliday && FnDirection < 0)
        return AdjBusinessDay(FnDirection - 1);

    const auto LeDay = RetFormat().GetEDay();
    if (LeDay != EDay::Sat && LeDay != EDay::Sun)
        return The;

    int LnCalendarDays = 0;
    if (FnDirection > 0)
        LnCalendarDays = (LeDay == EDay::Sat) ? 2 : 1;  // Sat/Sun -> Mon
    else
        LnCalendarDays = (LeDay == EDay::Sat) ? -1 : -2; // Sat/Sun -> Fri

    MnEpochTime += (ESecondsIn::Days * LnCalendarDays);
    UpdateAll();
    return The;
}

RA::Date RA::Date::ToNearestBusinessDay(const int FnDirection) const
{
    return The.Dup().ToNearestBusinessDay(FnDirection);
}

// -1 && +1 don't affect the day if it is a business day
RA::Date& RA::Date::ToNearestBusinessDay(const int FnDirection) 
{ 
    if (FnDirection == 0)
        return The;
    if (RetFormat().GetEDay() == EDay::Sat || RetFormat().GetEDay() == EDay::Sun || BxUsMarketHoliday())
    {
        if (FnDirection == 1)
            return AdjBusinessDay(1);
        else if(FnDirection == -1)
            return AdjBusinessDay(-1);
        switch (FnDirection)
        {
        case -1: return AdjBusinessDay(-1);
        case +1: return AdjBusinessDay(1);
        default: return AdjBusinessDay(FnDirection);
        }
    }
    else if (-1 <= FnDirection && FnDirection <= 1)
        return The;
    else
        return AdjBusinessDay(FnDirection);
}

RA::Date& RA::Date::SetToNoon()
{
    auto& LoFormat = RetFormat();
    LoFormat.tm_sec = 0;
    LoFormat.tm_min = 0;
    LoFormat.tm_hour = 12;
    SetDateTime();
    return The;
}

RA::Date& RA::Date::ZeroOutHourMinSec()
{
    auto& LoFormat = RetFormat();
    if (LoFormat.tm_sec == 0 && LoFormat.tm_min == 0 && LoFormat.tm_hour == 0)
        return The;
    LoFormat.tm_sec = 0;
    LoFormat.tm_min = 0;
    LoFormat.tm_hour = 0;
    SetDateTime();
    return The;
}

RA::Date& RA::Date::MoveToNewTimeZone(const ETimeZone FeNewZone)
{
    // involves adjust the actual time and to the new time zone
    const ETimeZone LeOldZone = MeZone;
    MeZone = FeNewZone;
    ResolveZone();
    if (MeZone == LeOldZone)
        return The;
    MnEpochTime += GetRelativeOffsetSeconds(LeOldZone, MeZone);
    UpdateAll();
    return The;
}

RA::Date& RA::Date::SetAsTimeZone(const ETimeZone FeNewZone)
{
    // does not adjust the time, only sets the new time zone and offset
    MeZone = FeNewZone;
    ResolveZone();
    UpdateAll();
    return The;
}



bool operator==(const RA::Date& Left, const xint Right) { return Left.GetEpochTime() == Right; }
bool operator!=(const RA::Date& Left, const xint Right) { return Left.GetEpochTime() != Right; }
bool operator>=(const RA::Date& Left, const xint Right) { return Left.GetEpochTime() >= Right; }
bool operator<=(const RA::Date& Left, const xint Right) { return Left.GetEpochTime() <= Right; }
bool operator> (const RA::Date& Left, const xint Right) { return Left.GetEpochTime() > Right; }
bool operator< (const RA::Date& Left, const xint Right) { return Left.GetEpochTime() < Right; }


bool operator==(const xint& Left, const RA::Date& Right) { return Left == Right.GetEpochTime(); }
bool operator!=(const xint& Left, const RA::Date& Right) { return Left != Right.GetEpochTime(); }
bool operator>=(const xint& Left, const RA::Date& Right) { return Left >= Right.GetEpochTime(); }
bool operator<=(const xint& Left, const RA::Date& Right) { return Left <= Right.GetEpochTime(); }
bool operator> (const xint& Left, const RA::Date& Right) { return Left > Right.GetEpochTime(); }
bool operator< (const xint& Left, const RA::Date& Right) { return Left < Right.GetEpochTime(); }

std::ostream& RA::operator<<(std::ostream& out, const RA::Date& obj)
{
        out << obj.GetStr();
    return out;
}

std::ostream& RA::operator<<(std::ostream& out, const xp<RA::Date> ptr)
{
        out << ptr->GetStr();
    return out;
}

void RA::Date::Format::UpdateBeforeMakeTime()
{
    // note: std::tm has tm_mday start at 1, not 0
    tm_year -= 1900;
    --tm_mon;
    tm_isdst = Cast<int>(SbUseDST); // safety
}

void RA::Date::Format::UpdateAfterMakeTime()
{
    // note: std::tm has tm_mday start at 1, not 0
    tm_year += 1900;
    ++tm_mon;
    ++tm_wday; // ignored by _mkgmtime
    ++tm_yday; // ignored by _mkgmtime
}
