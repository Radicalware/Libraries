#include "JSON.h"
#include "Macros.h"
#include <nlohmann/json.hpp>
#include <cctype>
#include <cwctype>

void RA::JSON::Print(const web::json::value& FoWebJson)
{
    Begin();
    if (FoWebJson.is_null())
    {
        cout << "{ null }\n";
        return;
    }
    std::cout << nlohmann::json::parse(FoWebJson.dump()).dump(4, ' ', true).c_str() << std::endl;
    RescueThrow();
}

void RA::JSON::Print(const RA::JSON& FoWebJson)
{
    Print(web::json::value(FoWebJson));
}

RA::JSON::~JSON()
{
}

RA::JSON::JSON(const xstring& FoString) : nlohmann::json(web::json::value::object())
{
    if (!FoString.Size())
        ThrowIt("No Input");
    Set(FoString);
}

RA::JSON::JSON(const std::string& FoString) : nlohmann::json(web::json::value::object())
{
    if (FoString.empty())
        ThrowIt("No Input");
    Set(xstring(FoString));
}

RA::JSON::JSON(const BSON::Value& FoBSON) : nlohmann::json(web::json::value::object())
{
    Set(FoBSON);
}

RA::JSON::JSON(const web::json::value& FoJson) : nlohmann::json(web::json::value::object())
{
    Set(FoJson);
}

void RA::JSON::operator=(const RA::JSON& Other)
{
    if (this == &Other)
        return;
    // The base copy assignment handles every value type in one pass (no per-type dispatch/re-boxing)
    nlohmann::json::operator=(static_cast<const nlohmann::json&>(Other));
}

void RA::JSON::operator=(JSON&& Other) noexcept
{
    if (this == &Other)
        return;
    // Steal the underlying value regardless of type (previous code deep-copied strings)
    nlohmann::json::operator=(static_cast<nlohmann::json&&>(Other));
}

RA::JSON& RA::JSON::operator[](const xstring& FsKey)
{
    const auto LsKey = FsKey.c_str();
    if (!contains(LsKey))
        emplace(LsKey, nullptr);
    return static_cast<RA::JSON&>(nlohmann::json::operator[](LsKey));
}

RA::JSON& RA::JSON::operator[](const char* FsKey)
{
    return The[xstring(FsKey)];
}

RA::JSON& RA::JSON::operator[](const xint Idx)
{
    Begin();
    if (!is_array())
        ThrowIt("JSON is not an array");
    return SCast<JSON&>(as_array().at(Idx));
    RescueThrow([&]() { GetPrettyJson().Print(); });
}

RA::JSON& RA::JSON::operator[](const int Idx)
{
    Begin();
    if (!is_array())
        ThrowIt("JSON is not an array");
    return SCast<JSON&>(as_array().at(Idx));
    RescueThrow([&]() { GetPrettyJson().Print(); });
}

const RA::JSON& RA::JSON::operator[](const xstring& FsKey) const
{
    return static_cast<const RA::JSON&>(nlohmann::json::at(FsKey.c_str()));
}

const RA::JSON& RA::JSON::operator[](const char* FsKey) const
{
    return static_cast<const RA::JSON&>(nlohmann::json::at(xstring(FsKey).c_str()));
}

const RA::JSON& RA::JSON::operator[](const xint Idx) const
{
    Begin();
    if (!is_array())
        ThrowIt("JSON is not an array");
    return SCast<const JSON&>(as_array().at(Idx));
    RescueThrow([&]() { GetPrettyJson().Print(); });
}

const RA::JSON& RA::JSON::operator[](const int Idx) const
{
    Begin();
    if (!is_array())
        ThrowIt("JSON is not an array");
    return SCast<const JSON&>(as_array().at(Idx));
    RescueThrow([&]() { GetPrettyJson().Print(); });
}

RA::JSON& RA::JSON::operator=(const char* FsValue)
{
    nlohmann::json::operator=(FsValue);
    return The;
}

RA::JSON& RA::JSON::operator=(const xstring& FsValue)
{
    nlohmann::json::operator=(FsValue.c_str());
    return The;
}

RA::BSON::Value RA::JSON::ToBSON(const xstring& FsObject)
{
    return bsoncxx::from_json(FsObject.c_str());
}

RA::JSON RA::JSON::FromCSV(const xstring& FsCSV)
{
    Begin();
    auto LoResult = RA::JSON::NewArray();
    const char* LpPos = FsCSV.c_str();
    const char* LpEnd = LpPos + FsCSV.size();

    // Single-pass field reader: appends one field to FsField, returns true if a row ended
    bool LbQuoted = false;
    constexpr auto ReadField = [](std::string& FsField, bool& LbQuoted, const char*& LpPos, const char* LpEnd) -> bool
        {
            FsField.clear();
            LbQuoted = (LpPos < LpEnd && *LpPos == '"');
            if (LbQuoted)
            {
                ++LpPos;
                while (LpPos < LpEnd)
                {
                    if (*LpPos == '"')
                    {
                        if (LpPos + 1 < LpEnd && LpPos[1] == '"') // escaped quote
                        {
                            FsField.push_back('"');
                            LpPos += 2;
                        }
                        else
                        {
                            ++LpPos;
                            break;
                        }
                    }
                    else
                        FsField.push_back(*LpPos++);
                }
            }
            while (LpPos < LpEnd && *LpPos != ',' && *LpPos != '\n' && *LpPos != '\r')
                FsField.push_back(*LpPos++);

            if (LpPos < LpEnd && *LpPos == ',')
            {
                ++LpPos;
                return false;
            }
            while (LpPos < LpEnd && (*LpPos == '\r' || *LpPos == '\n'))
                ++LpPos;
            return true;
        };

    // Header row
    xvector<xstring> LvHeaders;
    {
        std::string LsField;
        bool LbRowEnd = false;
        while (LpPos < LpEnd && !LbRowEnd)
        {
            LbRowEnd = ReadField(LsField, LbQuoted, LpPos, LpEnd);
            LvHeaders.push_back(xstring(LsField));
        }
    }

    if (!LvHeaders.size())
        return LoResult;

    // Data rows
    auto& LoArray = LoResult.as_array();
    xint LnRowIdx = 0;
    std::string LsField;
    while (LpPos < LpEnd)
    {
        auto LoRow = web::json::value::object();
        xint LnColIdx = 0;
        bool LbRowEnd = false;
        while (LpPos < LpEnd && !LbRowEnd)
        {
            LbRowEnd = ReadField(LsField, LbQuoted, LpPos, LpEnd);
            if (LnColIdx >= LvHeaders.size())
                continue;

            auto& LoCell = LoRow[LvHeaders[LnColIdx++]];
            if (!LsField.size())
            {
                LoCell = nullptr;
                continue;
            }

            // Quoted fields are always strings (faster: no numeric conversion attempted)
            if (LbQuoted)
            {
                LoCell = xstring(LsField).c_str();
                continue;
            }

            // Attempt full numeric conversion (defaults to double)
            char* LpNumEnd = nullptr;
            const double LnValue = std::strtod(LsField.c_str(), &LpNumEnd);
            if (LpNumEnd == LsField.c_str() + LsField.size() && LpNumEnd != LsField.c_str())
                LoCell = LnValue;
            else if (LsField == "true")
                LoCell = true;
            else if (LsField == "false")
                LoCell = false;
            else
                LoCell = xstring(LsField).c_str();
        }
        if (LnColIdx > 0)
            LoArray.push_back(std::move(LoRow));
    }
    return LoResult;
    RescueThrow();
}

RA::BSON::Value RA::JSON::ToBSON() const
{
    return ToBSON(GetSingleLineJson());
}

RA::JSON& RA::JSON::Remove(const xstring& FsKey)
{
    Begin();
    if (!Has(FsKey))
        ThrowIt("Key not found: " + FsKey);
    erase(FsKey);
    return The;
    Rescue([this]{ GetPrettyJson().Print(); });
}

RA::JSON& RA::JSON::RemoveIdx(const xint FnIdx)
{
    Begin();
    if (!is_array())
        ThrowIt("JSON value is not an array");
    if (FnIdx < 0 || FnIdx >= size())
        ThrowIt("Index out of bounds: ", FnIdx);
    erase(FnIdx);
    return The;
    Rescue([this]{ GetPrettyJson().Print(); });
}

RA::JSON& RA::JSON::InsertFront(const RA::JSON& FoJson)
{
    Begin();
    if (!is_array())
        ThrowIt("JSON value is not an array");
    if (size() == 0)
    {
        The[0] = FoJson;
        return The;
    }

    auto& LoArray = The.as_array();
    const auto LnSize = LoArray.size();
    LoArray.push_back(RA::JSON());
    for (xint i = LnSize; i > 0; i--)
        LoArray[i] = std::move(LoArray[i - 1]); // increase up one notch
    LoArray[0] = FoJson;
    return The;
    Rescue([this]{ GetPrettyJson().Print(); });
}

void RA::JSON::Set(xstring&& FoString)
{
    Begin();
    if (FoString.Last() == ',')
    {
        FoString.insert(FoString.begin(), '[');
        FoString.Last() = ']';
    }
    The = web::json::value::parse(SCast<std::string>(FoString.InRemove('$')));
    RescueThrow([&FoString]() { RA::JSON(FoString).GetPrettyJson().Print(); });
}

void RA::JSON::Set(const xstring& FoString)
{
    Begin();
    auto LoString = FoString;
    if (LoString.Last() == ',')
    {
        LoString.insert(LoString.begin(), '[');
        LoString.Last() = ']';
    }
    The = web::json::value::parse(SCast<std::string>(LoString.InRemove('$')));
    RescueThrow([&FoString]() { RA::JSON(FoString).GetPrettyJson().Print(); });
}

void RA::JSON::Set(const BSON::Value& FoBSON)
{
    Begin();
    Set(FoBSON.view());
    RescueThrow([this]() { GetPrettyJson().Print(); });
}

void RA::JSON::Set(const BSON::View& FoBSON)
{
    Begin();
    The = BSONViewToJson(FoBSON);
    RescueThrow([this]() { GetPrettyJson().Print(); });
}

void RA::JSON::Set(const web::json::value& FoJson)
{
    Begin();
    if (FoJson.is_null())
        return;
    nlohmann::json::operator=(static_cast<const nlohmann::json&>(FoJson));
    RescueThrow([this]() { GetPrettyJson().Print(); });
}

static xstring MakePascalCaseKey(const xstring& FsKey)
{
    if (FsKey.empty())
        return FsKey;
    xstring LsResult;
    LsResult.reserve(FsKey.size());
    const bool LbPreserveKey = FsKey.front() == '_'; // preserve keys like "_id"
    bool LbUpperNext = true;
    for (const auto LcChar : FsKey)
    {
        if (static_cast<unsigned char>(LcChar) > 0x7f)
            continue;
        if (LbPreserveKey)
        {
            LsResult += LcChar;
            continue;
        }
        if (LcChar == '_' || LcChar == '-' || LcChar == ' ')
        {
            LbUpperNext = true;
            continue;
        }
        LsResult += LbUpperNext ? static_cast<char>(std::toupper(static_cast<unsigned char>(LcChar))) : LcChar;
        LbUpperNext = false;
    }
    return LsResult;
}

static xstring MakeAsciiString(const xstring& FsValue)
{
    xstring LsResult;
    LsResult.reserve(FsValue.size());
    for (const auto LcChar : FsValue)
        if (static_cast<unsigned char>(LcChar) <= 0x7f)
            LsResult += LcChar;
    return LsResult;
}

static web::json::value PascalCaseValue(const web::json::value& FoJson)
{
    if (FoJson.is_object())
    {
        auto LoResult = web::json::value::object();
        for (const auto& LoPair : FoJson.get_ref<const nlohmann::json::object_t&>())
            LoResult[MakePascalCaseKey(LoPair.first)] = PascalCaseValue(LoPair.second);
            // PascalCaseValue(LoPair.second) recursivly sets straight value, obj or array
        return LoResult;
    }
    if (FoJson.is_array())
    {
        auto LoResult = web::json::value::array();
        int LnIdx = 0;
        for (const auto& LoItem : FoJson.get_ref<const nlohmann::json::array_t&>())
            LoResult[LnIdx++] = PascalCaseValue(LoItem);
        return LoResult;
    }
    return FoJson;
}

//RA::JSON& RA::JSON::SetKeyToUpperCase(const xstring& FsKey)
//{
//    Begin();
//    if (is_null())
//        return The;
//    The[WTXS(FsKey.ToUpper().ToStdWString())] = The[FsKey];
//    erase(FsKey);
//    return The;
//    Rescue([this]() { GetPrettyJson().Print(); });
//}
//
//RA::JSON& RA::JSON::SetKeyToPascalCase(const xstring& FsKey)
//{
//    Begin();
//    if (is_null())
//        return The;
//    The[MakePascalCaseKey(FsKey)] = The[FsKey];
//    erase(FsKey);
//    return The;
//    Rescue([this]() { GetPrettyJson().Print(); });
//}

RA::JSON& RA::JSON::SetKeyToUpperCase(const xstring& FsKey)
{
    Begin();
    if (is_null())
        return The;
    if (!Has(FsKey))
        ThrowIt("Key not found: " + FsKey);

    auto LsUpper = FsKey.ToUpper();

    auto LoVal = The[FsKey];
    erase(FsKey);
    The[LsUpper] = LoVal;
    return The;
    Rescue([this]() { GetPrettyJson().Print(); });
}

RA::JSON& RA::JSON::SetKeyToPascalCase(const xstring& FsKey)
{
    Begin();
    if (is_null())
        return The;
    if (!Has(FsKey))
        ThrowIt("Key not found: " + FsKey);
    auto LoVal = The[FsKey];
    erase(FsKey);
    The[MakePascalCaseKey(FsKey)] = LoVal;
    return The;
    Rescue([this]() { GetPrettyJson().Print(); });

}

RA::JSON& RA::JSON::SetPascalCaseKeys()
{
    Begin();
    if (is_null())
        return The;
    nlohmann::json::operator=(static_cast<const nlohmann::json&>(PascalCaseValue(The)));
    return The;
    Rescue([this]() { GetPrettyJson().Print(); });
}

RA::JSON RA::JSON::ToPascalCaseKeys() const
{
    Begin();
    return PascalCaseValue(The);
    Rescue([this]() { GetPrettyJson().Print(); });
}

static std::wstring UndoStringAccents(const std::wstring& FsValue)
{
    auto LsResult = std::wstring();
    LsResult.reserve(FsValue.size());

    for (const auto LcChar : FsValue)
    {
        switch (LcChar)
        {
        case 0x00C0: case 0x00C1: case 0x00C2: case 0x00C3: case 0x00C4: case 0x00C5: case 0x0100: case 0x0102: case 0x0104: LsResult += L'A'; break;
        case 0x00E0: case 0x00E1: case 0x00E2: case 0x00E3: case 0x00E4: case 0x00E5: case 0x0101: case 0x0103: case 0x0105: LsResult += L'a'; break;
        case 0x00C6: LsResult += L"AE"; break;
        case 0x00E6: LsResult += L"ae"; break;
        case 0x00C7: case 0x0106: case 0x0108: case 0x010A: case 0x010C: LsResult += L'C'; break;
        case 0x00E7: case 0x0107: case 0x0109: case 0x010B: case 0x010D: LsResult += L'c'; break;
        case 0x00D0: case 0x010E: case 0x0110: LsResult += L'D'; break;
        case 0x00F0: case 0x010F: case 0x0111: LsResult += L'd'; break;
        case 0x00C8: case 0x00C9: case 0x00CA: case 0x00CB: case 0x0112: case 0x0114: case 0x0116: case 0x0118: case 0x011A: LsResult += L'E'; break;
        case 0x00E8: case 0x00E9: case 0x00EA: case 0x00EB: case 0x0113: case 0x0115: case 0x0117: case 0x0119: case 0x011B: LsResult += L'e'; break;
        case 0x011C: case 0x011E: case 0x0120: case 0x0122: LsResult += L'G'; break;
        case 0x011D: case 0x011F: case 0x0121: case 0x0123: LsResult += L'g'; break;
        case 0x0124: case 0x0126: LsResult += L'H'; break;
        case 0x0125: case 0x0127: LsResult += L'h'; break;
        case 0x00CC: case 0x00CD: case 0x00CE: case 0x00CF: case 0x0128: case 0x012A: case 0x012C: case 0x012E: case 0x0130: LsResult += L'I'; break;
        case 0x00EC: case 0x00ED: case 0x00EE: case 0x00EF: case 0x0129: case 0x012B: case 0x012D: case 0x012F: case 0x0131: LsResult += L'i'; break;
        case 0x0134: LsResult += L'J'; break;
        case 0x0135: LsResult += L'j'; break;
        case 0x0136: LsResult += L'K'; break;
        case 0x0137: case 0x0138: LsResult += L'k'; break;
        case 0x0139: case 0x013B: case 0x013D: case 0x013F: case 0x0141: LsResult += L'L'; break;
        case 0x013A: case 0x013C: case 0x013E: case 0x0140: case 0x0142: LsResult += L'l'; break;
        case 0x00D1: case 0x0143: case 0x0145: case 0x0147: LsResult += L'N'; break;
        case 0x00F1: case 0x0144: case 0x0146: case 0x0148: case 0x0149: LsResult += L'n'; break;
        case 0x00D2: case 0x00D3: case 0x00D4: case 0x00D5: case 0x00D6: case 0x00D8: case 0x014C: case 0x014E: case 0x0150: LsResult += L'O'; break;
        case 0x00F2: case 0x00F3: case 0x00F4: case 0x00F5: case 0x00F6: case 0x00F8: case 0x014D: case 0x014F: case 0x0151: LsResult += L'o'; break;
        case 0x0152: LsResult += L"OE"; break;
        case 0x0153: LsResult += L"oe"; break;
        case 0x0154: case 0x0156: case 0x0158: LsResult += L'R'; break;
        case 0x0155: case 0x0157: case 0x0159: LsResult += L'r'; break;
        case 0x015A: case 0x015C: case 0x015E: case 0x0160: LsResult += L'S'; break;
        case 0x015B: case 0x015D: case 0x015F: case 0x0161: LsResult += L's'; break;
        case 0x00DF: LsResult += L"ss"; break;
        case 0x0162: case 0x0164: case 0x0166: LsResult += L'T'; break;
        case 0x0163: case 0x0165: case 0x0167: LsResult += L't'; break;
        case 0x00DE: LsResult += L"TH"; break;
        case 0x00FE: LsResult += L"th"; break;
        case 0x00D9: case 0x00DA: case 0x00DB: case 0x00DC: case 0x0168: case 0x016A: case 0x016C: case 0x016E: case 0x0170: case 0x0172: LsResult += L'U'; break;
        case 0x00F9: case 0x00FA: case 0x00FB: case 0x00FC: case 0x0169: case 0x016B: case 0x016D: case 0x016F: case 0x0171: case 0x0173: LsResult += L'u'; break;
        case 0x0174: LsResult += L'W'; break;
        case 0x0175: LsResult += L'w'; break;
        case 0x00DD: case 0x0178: case 0x0176: LsResult += L'Y'; break;
        case 0x00FD: case 0x00FF: case 0x0177: LsResult += L'y'; break;
        case 0x0179: case 0x017B: case 0x017D: LsResult += L'Z'; break;
        case 0x017A: case 0x017C: case 0x017E: LsResult += L'z'; break;
        default:
            if (LcChar >= 0x20 && LcChar < 0x7f)
                LsResult += LcChar;
            break;
        }
    }
    return LsResult;
}

static web::json::value RemoveAccentsValue(const web::json::value& FoJson, const xstring& FsKey)
{
    if (FoJson.is_object())
    {
        auto LoResult = web::json::value::object();
        for (const auto& LoPair : FoJson.get_ref<const nlohmann::json::object_t&>())
        {
            if (xstring(LoPair.first) == FsKey && LoPair.second.is_string())
                LoResult[LoPair.first] = xstring(UndoStringAccents(xstring(LoPair.second.get<std::string>()).ToStdWString())).c_str();
            else
                LoResult[LoPair.first] = RemoveAccentsValue(LoPair.second, FsKey);
        }
        return LoResult;
    }
    if (FoJson.is_array())
    {
        auto LoResult = web::json::value::array();
        int LnIdx = 0;
        for (const auto& LoItem : FoJson.get_ref<const nlohmann::json::array_t&>())
            LoResult[LnIdx++] = RemoveAccentsValue(LoItem, FsKey);
        return LoResult;
    }
    return FoJson;
}

RA::JSON RA::JSON::RemoveAccents(const xstring& FsKey) const
{
    return RemoveAccentsValue(The, FsKey);
}

static web::json::value RemoveAccentsAllValue(const web::json::value& FoJson)
{
    if (FoJson.is_object())
    {
        auto LoResult = web::json::value::object();
        for (const auto& LoPair : FoJson.get_ref<const nlohmann::json::object_t&>())
            LoResult[LoPair.first] = RemoveAccentsAllValue(LoPair.second);
        return LoResult;
    }
    if (FoJson.is_array())
    {
        auto LoResult = web::json::value::array();
        int LnIdx = 0;
        for (const auto& LoItem : FoJson.get_ref<const nlohmann::json::array_t&>())
            LoResult[LnIdx++] = RemoveAccentsAllValue(LoItem);
        return LoResult;
    }
    if (FoJson.is_string())
        return xstring(UndoStringAccents(xstring(FoJson.get<std::string>()).ToStdWString())).c_str();
    return FoJson;
}

RA::JSON RA::JSON::RemoveAccents() const
{
    return RemoveAccentsAllValue(The);
}

static web::json::value RemoveNonAsciiValue(const web::json::value& FoJson)
{
    if (FoJson.is_object())
    {
        auto LoResult = web::json::value::object();
        for (const auto& LoPair : FoJson.get_ref<const nlohmann::json::object_t&>())
            LoResult[MakeAsciiString(LoPair.first)] = RemoveNonAsciiValue(LoPair.second);
        return LoResult;
    }
    if (FoJson.is_array())
    {
        auto LoResult = web::json::value::array();
        int LnIdx = 0;
        for (const auto& LoItem : FoJson.get_ref<const nlohmann::json::array_t&>())
            LoResult[LnIdx++] = RemoveNonAsciiValue(LoItem);
        return LoResult;
    }
    if (FoJson.is_string())
        return MakeAsciiString(xstring(FoJson.get<std::string>())).c_str();
    return FoJson;
}

RA::JSON RA::JSON::RemoveNonAscii() const
{
    return RemoveNonAsciiValue(The);
}

TTT web::json::value RA::JSON::BSONElementToJson(const T& FoElem)
    requires BxSameType(T, BSON::DocElement) || BxSameType(T, BSON::ArrElement)
{
    switch (FoElem.type())
    {
        case bsoncxx::type::k_document:
            return BSONViewToJson(FoElem.get_document().value);
        case bsoncxx::type::k_array:
        {
            web::json::value LoArr = web::json::value::array();
            int LnIdx = 0;
            for (const auto& LoItem : FoElem.get_array().value)
                LoArr[LnIdx++] = BSONElementToJson(LoItem);
            return LoArr;
        }
        case bsoncxx::type::k_string:
        {
            const auto LoStr = FoElem.get_string().value;
            return xstring(LoStr.data(), LoStr.size());
        }
        case bsoncxx::type::k_int32:
            return FoElem.get_int32().value;
        case bsoncxx::type::k_int64:
            return FoElem.get_int64().value;
        case bsoncxx::type::k_double:
            return FoElem.get_double().value;
        case bsoncxx::type::k_bool:
            return FoElem.get_bool().value;
        case bsoncxx::type::k_null:
            return nullptr;
        case bsoncxx::type::k_oid:
            return xstring(FoElem.get_oid().value.to_string());
        case bsoncxx::type::k_date:
            return FoElem.get_date().value.count();
        default:
        {
            ThrowIt("Missing Type: ", (std::uint8_t)FoElem.type());
        }
    }
}

web::json::value RA::JSON::BSONViewToJson(const BSON::View& FoBSON)
{
    Begin();
    auto LoResult = web::json::value::object();
    for (const auto& LoElem : FoBSON)
    {
        const auto LsKey = xstring(LoElem.key().data(), LoElem.key().size());
        if (!LsKey.Size())
            continue;

        LoResult[LsKey.c_str()] = BSONElementToJson(LoElem);
    }
    return LoResult;
    Rescue();
}

xstring RA::JSON::GetPrettyJson(const int FnSpaceCount, const char FcIndentChar, const bool FbEnsureAscii) const
{
    Begin();
    if (The.is_null())
        return "{ null }\n";
    return nlohmann::json::parse(serialize())
        .dump(FnSpaceCount, FcIndentChar, FbEnsureAscii).c_str();
    RescueThrow();
}

xstring RA::JSON::GetSingleLineJson() const
{
    Begin();
    if (The.is_null())
        return "{ null }\n";
    return nlohmann::json::parse(serialize()).dump(4, ' ', true).c_str();
    RescueThrow();
}

void RA::JSON::PrintJson() const
{
    Begin();
    GetPrettyJson().Print();
    RescueThrow();
}

bool RA::JSON::BxValued() const
{
    Begin();
    if (is_null())
        return false;
    if (is_array())
        return as_array().size() > 0;
    if (is_object())
        return as_object().size() > 0;
    if (is_string())
        return !as_string().empty();
    return true; // Numerica & Bools are always true types
    ThrowIt("JSON is not a valued type: ", ToString());
    Rescue();
}

RA::JSON& RA::JSON::At(const xint Idx, const bool FbSilentError)
{
    Begin();
    if (!is_array())
        ThrowIt("JSON is not an array");
    return SCast<JSON&>(as_array().at(Idx));
    RescueThrow([&]() { if (!FbSilentError) GetPrettyJson().Print(); });
}

const RA::JSON& RA::JSON::At(const xint Idx, const bool FbSilentError) const
{
    return const_cast<JSON*>(this)->At(Idx, FbSilentError);
}

RA::JSON& RA::JSON::Last()
{
    Begin();
    if (!is_array())
        ThrowIt("JSON is not an array");
    if (as_array().size() == 0)
        ThrowIt("JSON array is empty");
    return SCast<JSON&>(as_array().at(as_array().size() - 1));
    RescueThrow([&]() { GetPrettyJson().Print(); });
}

const RA::JSON& RA::JSON::Last() const
{
    Begin();
    if (!is_array())
        ThrowIt("JSON is not an array");
    if (as_array().size() == 0)
        ThrowIt("JSON array is empty");
    return SCast<const JSON&>(as_array().at(as_array().size() - 1));
    RescueThrow([&]() { GetPrettyJson().Print(); });
}

RA::JSON& RA::JSON::KeyFC(const char* FsKey, const bool FbSilentError)
{
    Begin();
    if (!FsKey)
        ThrowIt("Null Key");
    return KeyFC(xstring(FsKey), FbSilentError);
    RescueThrow([&]() { if (!FbSilentError) GetPrettyJson().Print(); });
}

RA::JSON& RA::JSON::KeyFC(const xstring& FsKey, const bool FbSilentError)
{
    Begin();

    if (is_array())
    {
        if (size() == 1) {
            if (At(0).is_object())
                return SCast<JSON&>(At(0)[FsKey.c_str()]);
            ThrowIt("Index 0 has no object");
        }
        ThrowIt("JSON is an array, use At() instead of Key()");
    }
    else if (is_object())
    {
        auto& LoObject = as_object();
        const auto LoIt = LoObject.find(FsKey.c_str());
        if (LoIt != LoObject.cend())
            return SCast<JSON&>(const_cast<nlohmann::json&>(LoIt->second));
        ThrowIt("JSON Has No Key: ", FsKey);
    }
    ThrowIt("JSON is not an object");

    RescueThrow([&]() { if (!FbSilentError) GetPrettyJson().Print(); });
}

RA::JSON& RA::JSON::Key(const xstring& FsKey, const bool FbSilentError)
{
    Begin();

    if (is_array())
    {
        if (size() == 1) {
            if (At(0).is_object())
                return SCast<JSON&>(At(0)[FsKey]);
            ThrowIt("Index 0 has no object");
        }
        ThrowIt("JSON is an array, use At() instead of Key()");
    }
    else if (is_object())
    {
        auto& LoObject = as_object();
        const auto LoIt = LoObject.find(FsKey.c_str());
        if (LoIt != LoObject.cend())
            return SCast<JSON&>(const_cast<nlohmann::json&>(LoIt->second));
        ThrowIt("JSON Has No Key: ", FsKey);
    }
    ThrowIt("JSON is not an object");

    RescueThrow([&]() { 
        if (!FbSilentError) {
            cout << "Bad Key: " << FsKey << endl;
            GetPrettyJson().Print();
        }
    });
}

const RA::JSON& RA::JSON::KeyFC(const char* FsKey, const bool FbSilentError) const
{
    Begin();
    return const_cast<JSON*>(this)->KeyFC(FsKey, FbSilentError);
    Rescue([this]() { GetPrettyJson().Print(); });
}

const RA::JSON& RA::JSON::KeyFC(const xstring& FsKey, const bool FbSilentError) const
{
    Begin();
    return const_cast<JSON*>(this)->KeyFC(FsKey, FbSilentError);
    Rescue([this]() { GetPrettyJson().Print(); });
}

const RA::JSON& RA::JSON::Key(const xstring& FsKey, const bool FbSilentError) const
{
    Begin();
    return const_cast<JSON*>(this)->Key(FsKey, FbSilentError);
    Rescue([this]() { GetPrettyJson().Print(); });
}

bool RA::JSON::BxNullFC(const char* FsKey) const
{
    Begin();
    return KeyFC(FsKey).is_null();
    Rescue();
}

bool RA::JSON::BxNullFC(const xstring& FsKey) const
{
    Begin();
    return Key(FsKey).is_null();
    Rescue();
}

bool RA::JSON::BxNull() const
{
    Begin();
    if (is_object() || is_array())
    {
        if (Size() == 0)
            return true;
    }
    return is_null();
    Rescue();
}

bool RA::JSON::BxNull(const xstring& FsKey) const
{
    Begin();
    return Key(FsKey).is_null();
    Rescue();
}

void RA::JSON::operator<<(const RA::JSON& FoJson)
{
    Begin();
    if (!is_array())
    {
        if (IsNull() || Size() == 0)
            The = web::json::value::array();
        else
            ThrowIt("Cannot push to a non-array JSON value: ", ToString());
    }
    as_array().push_back(FoJson);
    Rescue();
}

void RA::JSON::operator<<(const RA::BSON::View& FoView)
{
    Begin();
    if (!is_array())
    {
        if (IsNull() || Size() == 0)
            The = web::json::value::array();
        else
            ThrowIt("Cannot push to a non-array JSON value: ", ToString());
    }
    const auto LoJSON = BSONViewToJson(FoView);
    as_array().push_back(LoJSON);
    Rescue();
}

void RA::JSON::ChangeKey(const xstring& FsFrom, const xstring& FsTo)
{
    auto LoJSON = The.Key(FsFrom);
    The.erase(FsFrom);
    The[FsTo] = LoJSON;
}

xstring RA::JSON::ToString() const
{
    if (is_string())
        return as_string();
    return xstring(to_string().c_str());
}

xstring RA::JSON::ToString(const web::json::value& FwObject)
{
    if (FwObject.is_string())
        return xstring(FwObject.get<std::string>());
    return xstring(FwObject.dump());
}
