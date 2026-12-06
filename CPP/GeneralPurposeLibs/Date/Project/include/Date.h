#pragma once

#include<sstream>
#include<math.h>
#include<string>
#include<memory>
#include <chrono>
#include "re2/re2.h"

#include "xstring.h"
#include "xvector.h"
#include "xmap.h"
#include "Macros.h"

// (737514 / 365.25) + 1

// 31 + 29 + 29 = 89 days

#if (defined(_WIN32) || defined(WIN32) || defined(_WIN64) || defined(WIN64))
#ifdef DLL_EXPORT
#define EXI __declspec(dllexport)
#else
#define EXI __declspec(dllimport)
#endif
#else
#define EXI
#endif


using xint = size_t;

namespace RA
{
    enum class ETimeZone
    {
        UTC,  // UTC Time Zone
        LOC,  // Local Time Zone (creation-time only; resolved to the true zone)

        // North America (Standard / Daylight)
        // Note: ET/CT/MT/PT are creation-time only (like LOC); they resolve to the
        //       concrete Standard or Daylight zone based on whether DST is active
        EST,  // Eastern Standard Time  (UTC-5)
        EDT,  // Eastern Daylight Time  (UTC-4)
        ET,   // Eastern Time           (resolves to EST or EDT)
        // Note: "CST" is unavailable (collides with the CST macro in RawMapping.h); use CT for Central Standard Time
        CDT,  // Central Daylight Time  (UTC-5)
        CT,   // Central Time           (UTC-6; resolves to CDT during DST)
        MST,  // Mountain Standard Time (UTC-7)
        MDT,  // Mountain Daylight Time (UTC-6)
        MT,   // Mountain Time          (resolves to MST or MDT)
        PST,  // Pacific Standard Time  (UTC-8)
        PDT,  // Pacific Daylight Time  (UTC-7)
        PT,   // Pacific Time           (resolves to PST or PDT)
        AKST, // Alaska Standard Time   (UTC-9)
        AKDT, // Alaska Daylight Time   (UTC-8)
        HST,  // Hawaii Standard Time   (UTC-10)
        AST,  // Atlantic Standard Time (UTC-4)
        ADT,  // Atlantic Daylight Time (UTC-3)
        NST,  // Newfoundland Standard Time (UTC-3:30)
        NDT,  // Newfoundland Daylight Time (UTC-2:30)

        // Europe
        GMT,  // Greenwich Mean Time         (UTC+0)
        BST,  // British Summer Time         (UTC+1)
        CET,  // Central European Time       (UTC+1)
        CEST, // Central European Summer Time(UTC+2)
        EET,  // Eastern European Time       (UTC+2)
        EEST, // Eastern European Summer Time(UTC+3)
        MSK,  // Moscow Standard Time        (UTC+3)

        // Asia / Pacific
        IST,  // India Standard Time         (UTC+5:30)
        HKT,  // Hong Kong Time              (UTC+8)
        SGT,  // Singapore Time              (UTC+8)
        JST,  // Japan Standard Time         (UTC+9)
        KST,  // Korea Standard Time         (UTC+9)
        ACST, // Australian Central Standard Time (UTC+9:30)
        ACDT, // Australian Central Daylight Time (UTC+10:30)
        AEST, // Australian Eastern Standard Time (UTC+10)
        AEDT, // Australian Eastern Daylight Time (UTC+11)
        NZST, // New Zealand Standard Time   (UTC+12)
        NZDT  // New Zealand Daylight Time   (UTC+13)
    };
    static const xmap<ETimeZone, xstring> SmZoneToStr{
        { ETimeZone::UTC,  "UTC"  },
        { ETimeZone::LOC,  "LOC"  },

        { ETimeZone::EST,  "EST"  },
        { ETimeZone::EDT,  "EDT"  },
        { ETimeZone::ET,   "ET"   },
        { ETimeZone::CDT,  "CDT"  },
        { ETimeZone::CT,   "CT"   },
        { ETimeZone::MST,  "MST"  },
        { ETimeZone::MDT,  "MDT"  },
        { ETimeZone::MT,   "MT"   },
        { ETimeZone::PST,  "PST"  },
        { ETimeZone::PDT,  "PDT"  },
        { ETimeZone::PT,   "PT"   },
        { ETimeZone::AKST, "AKST" },
        { ETimeZone::AKDT, "AKDT" },
        { ETimeZone::HST,  "HST"  },
        { ETimeZone::AST,  "AST"  },
        { ETimeZone::ADT,  "ADT"  },
        { ETimeZone::NST,  "NST"  },
        { ETimeZone::NDT,  "NDT"  },

        { ETimeZone::GMT,  "GMT"  },
        { ETimeZone::BST,  "BST"  },
        { ETimeZone::CET,  "CET"  },
        { ETimeZone::CEST, "CEST" },
        { ETimeZone::EET,  "EET"  },
        { ETimeZone::EEST, "EEST" },
        { ETimeZone::MSK,  "MSK"  },

        { ETimeZone::IST,  "IST"  },
        { ETimeZone::HKT,  "HKT"  },
        { ETimeZone::SGT,  "SGT"  },
        { ETimeZone::JST,  "JST"  },
        { ETimeZone::KST,  "KST"  },
        { ETimeZone::ACST, "ACST" },
        { ETimeZone::ACDT, "ACDT" },
        { ETimeZone::AEST, "AEST" },
        { ETimeZone::AEDT, "AEDT" },
        { ETimeZone::NZST, "NZST" },
        { ETimeZone::NZDT, "NZDT" }
    };

    // Fixed offset from UTC in minutes (LOC is intentionally absent; it is resolved at creation)
    static const xmap<ETimeZone, int> SmZoneToOffsetMinutes{
        { ETimeZone::UTC,     0 },

        { ETimeZone::EST,  -300 },
        { ETimeZone::EDT,  -240 },
        { ETimeZone::ET,   -300 },
        { ETimeZone::CDT,  -300 },
        { ETimeZone::CT,   -360 },
        { ETimeZone::MST,  -420 },
        { ETimeZone::MDT,  -360 },
        { ETimeZone::MT,   -420 },
        { ETimeZone::PST,  -480 },
        { ETimeZone::PDT,  -420 },
        { ETimeZone::PT,   -480 },
        { ETimeZone::AKST, -540 },
        { ETimeZone::AKDT, -480 },
        { ETimeZone::HST,  -600 },
        { ETimeZone::AST,  -240 },
        { ETimeZone::ADT,  -180 },
        { ETimeZone::NST,  -210 },
        { ETimeZone::NDT,  -150 },

        { ETimeZone::GMT,     0 },
        { ETimeZone::BST,    60 },
        { ETimeZone::CET,    60 },
        { ETimeZone::CEST,  120 },
        { ETimeZone::EET,   120 },
        { ETimeZone::EEST,  180 },
        { ETimeZone::MSK,   180 },

        { ETimeZone::IST,   330 },
        { ETimeZone::HKT,   480 },
        { ETimeZone::SGT,   480 },
        { ETimeZone::JST,   540 },
        { ETimeZone::KST,   540 },
        { ETimeZone::ACST,  570 },
        { ETimeZone::ACDT,  630 },
        { ETimeZone::AEST,  600 },
        { ETimeZone::AEDT,  660 },
        { ETimeZone::NZST,  720 },
        { ETimeZone::NZDT,  780 }
    };

    enum class ETimeFormat
    {
        None,
        Date,     // "2021-06-23"
        DateTime, // "2021-06-23 20:00:00"
        Weekday,  // "(2026)-(7|Jul)-(24|Fri) (13:04:16)"
        Epoch,    // "1624473600"
        Numeric,  // "20210623200000" >> 2021 06 23 20 00 00
        EpochEvenMilliseconds, // "1624473600000" rounded to nearest second

        DateNZ,     // "2021-06-23"
        DateTimeNZ, // "2021-06-23 20:00:00"
        WeekdayNZ,  // "(2026)-(7|Jul)-(24|Fri) (13:04:16)"
        EpochNZ,    // "1624473600"
        NumericNZ,  // "20210623200000" >> 2021 06 23 20 00 00
        EpochEvenMillisecondsNZ // "1624473600000" rounded to nearest second
    };


    enum class EMonth { None, Jan, Feb, Mar, Apr, May, Jun, Jul, Aug, Sep, Oct, Nov, Dec };
    enum class EDay { None, Sun, Mon, Tue, Wed, Thr, Fri, Sat };

    extern EXI const xvector<EMonth> SvMonths;
    extern EXI const xvector<EDay>   SvDays;

    extern EXI const xmap<EMonth, xstring> SmMonthToStr;
    extern EXI const xmap<EMonth, xstring> SmLongMonthToStr;
    extern EXI const xmap<EDay, xstring>   SmDayToStr;
    extern EXI const xmap<EDay, xstring>   SmLongDayToStr;

    struct ESecondsIn
    {
        istatic CST xint Minutes = 60;
        istatic CST xint Hours = Minutes * 60;
        istatic CST xint Days = Hours * 24;
        istatic CST xint Year = SCast<xint>(Days * 365.25);
    };

    class EXI Date
    {
    public:
        using SteadyClock = std::chrono::steady_clock;
        using EpochTime = std::time_t;
        using ChronoMilliseconds = std::chrono::time_point<std::chrono::system_clock, std::chrono::milliseconds>;
        using ChronoSeconds = std::chrono::time_point<std::chrono::system_clock, std::chrono::seconds>;

        // Exact Same Setup As "std::tm" but easier to read vars
        class Format : private std::tm
        {
            friend class RA::Date;
            // NOTES: Format(2026, 1, 25) = Year 2026, January, 25th
            //       std::tm{2026, 1, 25} = Year 126, February, 26th
            void UpdateBeforeMakeTime();
            void UpdateAfterMakeTime();
        public:
            auto GetSec()     const { return tm_sec;  }
            auto GetMin()     const { return tm_min;  }
            auto GetHour()    const { return tm_hour; }
            auto GetDay()     const { return tm_mday; }
            auto GetMonth()   const { return tm_mon;  }
            auto GetYear()    const { return tm_year; }
            auto GetWeekDay() const { return tm_wday; }
            auto GetYearDay() const { return tm_yday; }

            auto GetEMonth() const { return static_cast<EMonth>(tm_mon); }
            auto GetEDay()   const { return static_cast<EDay>(tm_wday); }

            auto GetWeekdayStr() const { return SmDayToStr.at(GetEDay()); }
            auto GetMonthStr()   const { return SmMonthToStr.at(GetEMonth()); }

            auto GetDaylightSavingsTimeFlag() const { return tm_isdst; }

            EXI friend std::ostream& operator<<(std::ostream& out, const Format& obj);
        };

        void Clear();
        Date& UpdateAll();
        Date& UpdateStr();
        Date& CreateStr();
        Date& CreateAll(const RA::ETimeFormat FeFormat = RA::ETimeFormat::None);
        void  AutoCreateAll();
        ~Date();
        Date();
        bool IsNull() const;
        bool operator!() const;
        explicit operator bool() const;

        Date(ETimeZone FeEZone);
        Date(ETimeZone FeZone, xint FnEpochTime);
        Date(ETimeZone FeZone, ChronoMilliseconds FnChronoTime);
        Date(ETimeZone FeZone, ChronoSeconds FnChronoTime);

        // Format: "2021-06-23 20:00:00"
        Date(ETimeZone FeZone, const xstring& FsDateTime, const bool FbYYYYMMDD = true);
        Date(ETimeZone FeZone, const Format& FoFormat);
        Date(ETimeZone FeZone, int FnYear, int FnMonth, int FnDay, int FnHour, int FnMin, int FnSecond);
        Date(ETimeZone FeZone, int FnYear, int FnMonth, int FnDay);

        Date(ETimeZone FeZone, const Date& Other);
        Date(ETimeZone FeZone, Date&& Other) noexcept;
        Date(const Date& Other);
        Date(Date&& Other) noexcept;

        void operator=(const xint FnTime);
        void operator=(const Date::EpochTime FnTime);
        void operator=(const Date& Other);
        void operator=(Date&& Other) noexcept;

        Date Dup() const;

    private:
        IS bool SbAutoFormat = false;
        IS bool SbAutoCreateString = false;
        IS bool SbUseDST = false;
        IS RA::ETimeFormat SeDefaultStrFormat = RA::ETimeFormat::DateTime;
    public:
        static void SetAutoFormat(bool SbEnable);
        static void SetAutoCreateStrings(bool SbEnable);
        static void SetDefaultStrFormat(RA::ETimeFormat FeFormat);
        static void SetUseDST(bool SbEnable);

        IS bool BxAutoFormat() { return SbAutoFormat; }
        IS bool BxAutoCreateStrings() { return SbAutoCreateString; }
        IS bool BxUseDST() { return SbUseDST; }
        bool BxFuture();
        bool BxPast();
        bool BxWeekend() const;
        bool BxWeekend();
    private:

        const xstring& RetWeekdayTimeStr();
        const xstring& RetWeekdayTimeStrNZ();
        const xstring& RetDateTimeStr();
        const xstring& RetDateTimeStrNZ();
        const xstring& RetDateStr();
        const xstring& RetDateStrNZ();
        const xstring& RetEpochTimeStr();
        const xstring& RetEpochTimeStrNZ();
        const xstring& RetNumericTimeStr();
        const xstring& RetNumericTimeStrNZ();
        const xstring& RetEpochTimeEvenMillisecondsStr();
        const xstring& RetEpochTimeEvenMillisecondsStrNZ();
    public:
        ETimeZone GetZone() const;

        const xstring&  GetStr() const ;
        const xstring&  RetStr(RA::ETimeFormat FeFormat = ETimeFormat::None);
              xstring   RetStr(RA::ETimeFormat FeFormat = ETimeFormat::None) const;
        const xstring&  NewStr(RA::ETimeFormat FeFormat = ETimeFormat::None);
              xstring   NewStr(RA::ETimeFormat FeFormat = ETimeFormat::None) const;

        
        const RA::Date::Format& GetFormat() const;
        RA::Date::Format&       RetFormat();
        bool            BxFormatted() const;
        bool            BxHasString() const;
        static int      GetDaysInMonth(const int FnYear, const int FnMonth);
        int             GetDaysInMonth();
        void            ClampDayToMonth();
        static bool     BxLeapYear(int FnYear);
        bool            BxLeapYear();
        bool            BxEvenHour();
        bool            BxEvenHour(const int FnRound);

        Date::EpochTime    GetEpochTime() const;
        ChronoMilliseconds GetChronoMilliseconds() const;
        ChronoSeconds      GetChronoSeconds() const;

        xint            GetEpochTimeInt()   const;
        int             GetEpochTimeInt32() const;
        xint            GetEpochTimeInt64() const;
        xint            GetEpochTimeEvenMilliseconds() const { return static_cast<xint>(MnEpochTime) * 1000; }

        static void     SetComputerEZone();
        static void     ConfigureZoneOffsetMap(); // one-time setup of SmZoneOffsetSeconds (incl. resolved LOC offset)
        static int      GetLocalOffsetFromUTC();
        static int      GetZoneOffsetMinutes(const ETimeZone FeEZone);
        static int      GetZoneOffsetSeconds(const ETimeZone FeEZone);
        static int      GetZoneOffsetHours(const ETimeZone FeEZone);
        static ETimeZone GetLocalETimeZone();
        static int      ConvertOffsetToHours(const ETimeZone FeEZone);
        static int      GetRelativeOffsetSeconds(const ETimeZone FeFrom, const ETimeZone FeTo);
        static int      GetRelativeOffsetHours(const ETimeZone FeFrom, const ETimeZone FeTo);
               int      GetSecondsOffset() const;
               int      GetHoursOffset() const;
               int      GetFlippedOffsetHours() const;
               int      GetFlippedOffsetSeconds() const;

        Date ToUTC() const;
        Date ToLocal() const;

        Date& SetYear(const int FnYear);
        Date& SetMonth(const int FnMonth);
        Date& SetDay(const int FnDay);
        Date& SetHour(const int FnHour);
        Date& SetMin(const int FnMin);
        Date& SetSecond(const int FnSecond);

        Date& AdjYear(const int FnYear);
        Date& AdjMonth(const int FnMonth);
        Date& AdjDay(const int FnDay);
        Date& AdjHour(const int FnHour);
        Date& AdjMin(const int FnMin);
        Date& AdjSecond(const int FnSecond);

        Date ToYear(const int FnYear) const;
        Date ToMonth(const int FnMonth) const;
        Date ToDay(const int FnDay) const;
        Date ToHour(const int FnHour) const;
        Date ToMin(const int FnMin) const;
        Date ToSecond(const int FnSecond) const;

        Date& AdjBusinessDay(const int FnDay, const bool FbSkipHolidays = true);
        Date  ToBusinessDay(const int FnDay, const bool FbSkipHolidays = true) const;

        static bool BxUsMarketHoliday(const int FnYear, const int FnMonth, const int FnDay);
        bool BxUsMarketHoliday() const;
        bool BxUsMarketHoliday();

        Date& AdjNearestBusinessDay(const int FnDirection);

        Date&  ToNearestBusinessDay(const int FnDirection);
        Date   ToNearestBusinessDay(const int FnDirection) const;

        Date& SetToNoon();
        Date& ZeroOutHourMinSec();

        ISC double SnDaysInMonth = 365.25 / 12;

        Date& MoveToNewTimeZone(const ETimeZone FeNewZone);
        Date& SetAsTimeZone(const ETimeZone FeNewZone);

    private:
        // Core Data Members that make up RA::Date
        IS int  SnLocalHoursOffset = 0;
        IS int  SnLocalSecondsOffset = 0;
        IS bool SbLocalIsDST = false;

        IS bool SbZoneOffsetMapConfigured = false;
        IS xmap<ETimeZone, int> SmZoneOffsetSeconds;

        IS bool SbEZoneCalculated = false;
        void ResolveZone(); // LOC is creation-time only; converts it to the true local zone
        void SetEpochTime(const Date::EpochTime FnEpochTime);
        void SetDateTime(int FnYear, int FnMonth, int FnDay, int FnHour = 0, int FnMin = 0, int FnSecond = 0);
        void SetDateTime();

        ETimeZone MeZone = ETimeZone::LOC;
        Date::EpochTime MnEpochTime = 0;
        ETimeFormat MeStrFormat = ETimeFormat::DateTime;
        xp<xstring> MsStrPtr = nullptr;
        xp<Format>  MoFormatPtr = nullptr;

    public:
        bool BxLOC() const;
        bool BxUTC() const;
        bool operator==(const Date& Other) const;
        bool operator==(const xint  FnTime) const;
        bool operator==(const Date::EpochTime FnTime) const;

        bool operator!=(const Date& Other) const;
        bool operator>=(const Date& Other) const;
        bool operator<=(const Date& Other) const;
        bool operator> (const Date& Other) const;
        bool operator< (const Date& Other) const;

        Date  operator+(const xint FnSeconds) const;
        Date  operator-(const xint FnSeconds) const;
        Date  operator*(const xint FnFactor)  const;
        Date  operator/(const xint FnDivisor) const;
        xint  operator-(const Date& Other)    const;

        Date& operator+=(const xint FnSeconds);
        Date& operator-=(const xint FnSeconds);
        Date& operator*=(const xint FnFactor);
        Date& operator/=(const xint FnDivisor);

    private:
        istatic const re2::RE2 SoRe2RegexFullUTC =
            re2::RE2(R"(\d{4}-\d{2}-\d{2}T\d{2}:\d{2}:\d{2}\.\d{3}Z)");
        istatic const std::regex SoStdRegexFullUTC =
            std::regex(R"((\d{4})-(\d{2})-(\d{2})T(\d{2}):(\d{2}):(\d{2})\.(\d{3})Z)");
        istatic const re2::RE2 SoRe2RegexFull =
            re2::RE2(R"(^(\d{4})[^\d]+(\d{2})[^\d]+(\d{2})[^\d]+(\d{2})[^\d]+(\d{2})[^\d]+(\d{2}).*$)");
        istatic const std::regex SoStdRegexFull =
            std::regex(R"(^(\d{4})[^\d]+(\d{2})[^\d]+(\d{2})[^\d]+(\d{2})[^\d]+(\d{2})[^\d]+(\d{2}).*$)");
        istatic const std::regex SoStdRegexHalf =
            std::regex(R"(^(\d{4})[^\d]+(\d{2})[^\d]+(\d{2}).*$)");

        // Global Operators
        EXI friend std::ostream& operator<<(std::ostream& out, const RA::Date& obj);
        EXI friend std::ostream& operator<<(std::ostream& out, const xp<RA::Date> ptr);
    };

    inline static const xp<Date> SoTodayLOCPtr = MKP<RA::Date>(RA::ETimeZone::LOC, true);
    inline static const xp<Date> SoTodayUTCPtr = MKP<RA::Date>(RA::ETimeZone::UTC, true);

    static const inline Date& GetTodayLOC() { return *RA::SoTodayLOCPtr; }
    static const inline Date& GetTodayUTC() { return *RA::SoTodayUTCPtr; }

    static const inline xp<Date>& GetTodayLOCPtr() { return RA::SoTodayLOCPtr; }
    static const inline xp<Date>& GetTodayUTCPtr() { return RA::SoTodayUTCPtr; }
};

EXI bool operator==(const RA::Date& Left, const xint Right);
EXI bool operator!=(const RA::Date& Left, const xint Right);
EXI bool operator>=(const RA::Date& Left, const xint Right);
EXI bool operator<=(const RA::Date& Left, const xint Right);
EXI bool operator> (const RA::Date& Left, const xint Right);
EXI bool operator< (const RA::Date& Left, const xint Right);

EXI bool operator==(const xint& Left, const RA::Date& Right);
EXI bool operator!=(const xint& Left, const RA::Date& Right);
EXI bool operator>=(const xint& Left, const RA::Date& Right);
EXI bool operator<=(const xint& Left, const RA::Date& Right);
EXI bool operator> (const xint& Left, const RA::Date& Right);
EXI bool operator< (const xint& Left, const RA::Date& Right);

namespace std {
    template <>
    struct hash<RA::Date> {
        inline xint operator()(const RA::Date& FoDate) const {
            return std::hash<xint>{}(FoDate.GetEpochTimeEvenMilliseconds());
        }
    };
};

