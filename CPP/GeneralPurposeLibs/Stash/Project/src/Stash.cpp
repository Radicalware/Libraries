#include "Stash.h"
#include "Macros.h"
#include <bson/bson.h>
#include <mutex>
#include <algorithm>


namespace RA
{ 
    Mongo::Instance SoStashMongoInstance{};

    Mongo::Client& Stash::Handle::GetClient() const
    {
        Begin();
        if (!MoClientPtr.has_value())
            ThrowIt("No Client");
        auto& LoEntry = *MoClientPtr;
        if(LoEntry)
            return *LoEntry;
        ThrowIt("No LoEntry");
        Rescue();
    }

    void Stash::Handle::SetDatabase(const xstring& FsDatabase)
    {
        Begin();
        MsDatabase = FsDatabase;
        MoDatabase = GetClient()[MsDatabase.Ptr()];
        MoCollection = Mongo::Collection{};
        Rescue();
    }

    void Stash::Handle::SetCollection(const xstring & FsCollection)
    {
        Begin();
        if (!MoDatabase)
            ThrowIt("Database Not Set");
        MsCollection = FsCollection;
        MoCollection = MoDatabase[FsCollection.Ptr()];
        Rescue();
    }

    void Stash::Handle::Destroy()
    {
        {
            const auto LoIt = RA::Stash::SmThreadIDHandle.find(MnID);
            if (LoIt != RA::Stash::SmThreadIDHandle.end())
            {
                auto LoLock = RA::Stash::SmThreadIDHandle.NewLock();
                RA::Stash::SmThreadIDHandle.erase(LoIt);
            }
        }
        MoDatabase = Mongo::Database{};
        MoCollection = Mongo::Collection{};
        if (MoClientPtr.has_value())
            (**MoClientPtr).reset();
        MoClientPtr.reset();
    }

    Stash::Handle::~Handle()
    {
        Destroy();
    }

    xp<RA::Stash::Handle> Stash::NewHandle(const xstring& FsDatabase, const xstring& FsCollection)
    {
        auto LoHandlePtr = MKP<RA::Stash::Handle>();
        GET(LoHandle);
        LoHandle.MsDatabase   = (FsDatabase.empty()   ? MsThreadDB : FsDatabase);
        LoHandle.MsCollection = (FsCollection.empty() ? MsThreadCollection : FsCollection);
        if (!LoHandle.MsDatabase)
            ThrowIt("No Database");
        if (!LoHandle.MsCollection)
            ThrowIt("No Collection");
        LoHandle.MoClientPtr = SmServerPool[MsURL].acquire();
        LoHandle.MnID = std::this_thread::get_id();
        {
            auto LoLock = SmThreadIDHandle.NewLock();
            SmThreadIDHandle[LoHandle.MnID] = LoHandlePtr;
        }
        LoHandle.SetDatabase(LoHandle.MsDatabase);
        LoHandle.SetCollection(LoHandle.MsCollection);
        return LoHandlePtr;
    }

    void Stash::ReAssertHandle(xp<Handle>& FoHandlePtr)
    {
        Begin();
        GET(FoHandle);
        if (!FoHandle.MsDatabase || !FoHandle.MsCollection)
            ThrowIt("Handle Not Configured");
        FoHandle.MnID = std::this_thread::get_id();
        SmThreadIDHandle[FoHandle.MnID] = FoHandlePtr;
        Rescue();
    }

    void Stash::DeleteDatabase(const xstring& FsDatabase)
    {
        Begin();
        if (FsDatabase.empty())
            ThrowIt("No Database");
        auto LoClientPtr = SmServerPool[MsURL].acquire();
        (*LoClientPtr)[FsDatabase.Ptr()].drop();
        Rescue();
    }

    xvector<xstring> Stash::GetDatabaseNames()
    {
        Begin();
        auto LoClientPtr = SmServerPool[MsURL].acquire();
        auto LoDatabases = LoClientPtr->list_databases();
        xvector<xstring> LvDatabaseNames;
        for (auto& LoDatabase : LoDatabases)
            LvDatabaseNames << RA::JSON(bsoncxx::to_json(LoDatabase)).Key<xstring>(L"name");
        return LvDatabaseNames;
        Rescue();
    }

}

const xstring& RA::Stash::GetThreadDbName()
{
    Begin();
    return GetHandle().MsDatabase;
    Rescue();
}

const xstring& RA::Stash::GetThreadCollectionName()
{
    Begin();
    return GetHandle().MsCollection;
    Rescue();
}

const xint RA::Stash::GetThreadDocumentCount()
{
    Begin();
    return GetHandle().MoCollection.count_documents({});
    Rescue();
}

auto RA::Stash::GetThreadDbCollectionNames() -> std::tuple<xstring, xstring>
{
    Begin();
    const auto& LoHandle = GetHandle();
    return std::make_tuple(LoHandle.MsDatabase, LoHandle.MsCollection);
    Rescue();
}

RA::Stash::Stash(const xstring& URL, const xint FnMaxPoolSize)
{
    Begin();
    MsURL = URL;
    if(!SoDefault.MsURI)
    {
        SoDefault.MsURI = URL;
        SoDefault.MoClientPtr = MKP<Mongo::Client>(Mongo::URI(URL.Ptr()));
    }
    auto LnThreads = (FnMaxPoolSize > 0) ? FnMaxPoolSize : SnMaxMongoPoolSize;
    {
        auto Lock = SmURI.NewLock();
        if (!SmURI.Has(MsURL))
        {
            auto LsURI = MsURL;
            LsURI += (MsURL.Has('?') ? "&maxPoolSize=" : "/?maxPoolSize=");
            LsURI += RA::ToXString(LnThreads);
            SmURI.AddPair(MsURL, Mongo::URI(LsURI.c_str()));
        }

        if (!SmServerPool.Has(URL))
            SmServerPool.AddPair(URL, MKP<Mongo::Pool>(SmURI[MsURL]));
    }

    Rescue();
}


RA::Stash::Stash(const Stash& Other)
{
    Begin();
    *this = Other;
    Rescue();
}

RA::Stash::Stash(Stash&& Other) noexcept
{
    *this = std::move(Other);
}

RA::Stash::~Stash()
{

}

void RA::Stash::ShutdownServerPools()
{
    Begin();
    SmServerPool.erase(SmServerPool.begin(), SmServerPool.end());
    Rescue();
}

void RA::Stash::operator=(const Stash& Other)
{
    Begin();
    MsURL = Other.MsURL;
    {
        auto Lock = SmURI.NewLock();
        if (!SmServerPool.Has(MsURL))
            SmServerPool.AddPair(MsURL, MKP<Mongo::Pool>(SmURI[MsURL]));
    }
    Rescue();
}

void RA::Stash::operator=(Stash&& Other) noexcept
{
    MsURL = std::move(Other.MsURL);
    {
        auto Lock = SmURI.NewLock();
        if (!SmServerPool.Has(MsURL))
            SmServerPool.AddPair(MsURL, MKP<Mongo::Pool>(SmURI[MsURL]));
    }
}

bool RA::Stash::BxHandled() const
{
    Begin();
    return SmThreadIDHandle.contains(std::this_thread::get_id());
    Rescue();
}

auto RA::Stash::GetHandle()->RA::Stash::Handle&
{
    Begin();
    const auto ThreadID = std::this_thread::get_id();
    const auto LoIt = SmThreadIDHandle.find(ThreadID); // single lookup on the hot path
    if (LoIt == SmThreadIDHandle.end())
        ThrowIt("No Handle");
    auto LoHandlePtr = LoIt->second.lock();
    if (!LoHandlePtr)
        ThrowIt("Handle Expired");
    return *LoHandlePtr;
    Rescue();
}

auto RA::Stash::GetHandlePtr()->xp<RA::Stash::Handle>
{
    Begin();
    const auto ThreadID = std::this_thread::get_id();
    const auto LoIt = SmThreadIDHandle.find(ThreadID); // single lookup on the hot path
    if (LoIt == SmThreadIDHandle.end())
        ThrowIt("No Handle");
    return LoIt->second.lock();
    Rescue();
}

void RA::Stash::SetDefaultThreadDatabase(const xstring& FsDatabase)
{
    Begin();
    MsThreadDB = FsDatabase;
    Rescue();
}

void RA::Stash::SetDefaultThreadCollection(const xstring& FsCollection)
{
    Begin();
    MsThreadCollection = FsCollection;
    Rescue();
}

void RA::Stash::SetUniqueIndex(const xstring& Key, const bool FbAscending)
{
    Begin()
    auto LoIndexBuilder = BSON::Builder();
    LoIndexBuilder.append(BSON::KVP(Key.ToStdString(), static_cast<int>(FbAscending))); // 1 for ascending order
    auto LoOptions = mongocxx::options::index{};
    if(Key != "_id")
        LoOptions.unique(true);
    GetCollection().create_index(LoIndexBuilder.view(), LoOptions);
    Rescue();
}

Mongo::Database& RA::Stash::GetDatabase()
{
    Begin();
    return GetHandle().MoDatabase;
    Rescue();
}

Mongo::Collection& RA::Stash::GetCollection()
{
    Begin();
    return GetHandle().MoCollection;
    Rescue();
}

bool RA::Stash::BxCollection(const xstring& FsCollection)
{
    return GetDatabase().has_collection(FsCollection.Ptr());
}

void RA::Stash::DropCollection()
{
    Begin();
    GetCollection().drop();
    Rescue();
}

void RA::Stash::EraseCollection()
{
    Begin();
    GetCollection().delete_many({});
    Rescue();
}

RA::BSON::Result::InsertOne RA::Stash::operator<<(const BSON::Value& FoView)
{
    Begin();
    return GetCollection().insert_one(FoView.view());
    Rescue();
}

RA::BSON::Result::InsertOne RA::Stash::operator<<(const xstring& FoJsonStr)
{
    Begin();
    return *this << bsoncxx::from_json(FoJsonStr.c_str());
    Rescue();
}

RA::JSON RA::Stash::CursorToJSON(BSON::Cursor& FoCursor)
{
    Begin();
    auto LoJSON = RA::JSON::NewArray();
    for (const BSON::View& LoView : FoCursor)
        LoJSON << LoView;
    if (LoJSON.Size() == 1)
        return LoJSON.At(0);
    return LoJSON;
    Rescue();
}

RA::JSON RA::Stash::CursorToJSONAsArray(BSON::Cursor& FoCursor)
{
    Begin();
    auto LoJSON = RA::JSON::NewArray();
    for (const BSON::View& LoView : FoCursor)
        LoJSON << LoView;
    return LoJSON;
    Rescue();
}

RA::JSON RA::Stash::ToJSON(const EOrder FnOrder)
{
    Begin();
    auto LoCursor = GetCollection().find(
        BSON::NewBuilderKVP(),
        GetFind(FnOrder)
    );
    return RA::Stash::CursorToJSON(LoCursor);
    Rescue();
}

bool RA::Stash::BxHasDatabaseCollection(const xstring& FsDatabase, const xstring& FsCollection)
{
    Begin();
    auto LoClientPtr = SmServerPool[MsURL].acquire();
    if (!LoClientPtr)
        ThrowIt("No Client");
    auto LoDatabase = (*LoClientPtr)[FsDatabase.Ptr()];
    if (!LoDatabase)
        ThrowIt("No Database");
    return LoDatabase.has_collection(FsCollection.Ptr());
    Rescue();
}

bool RA::Stash::BxHasDatabaseCollectionSingleThread(const xstring& FsDatabase, const xstring& FsCollection)
{
    Begin();
    auto LoLock = SoDefault.MoMutex.NewLock();
    if (!SoDefault.MsURI)
        ThrowIt("No Default URI");
    const auto& LoClient = *SoDefault.MoClientPtr;
    auto LoDatabase = LoClient[FsDatabase.Ptr()];
    if (!LoDatabase)
        ThrowIt("No Database");
    return LoDatabase.has_collection(FsCollection.Ptr());
    Rescue();
}

RA::JSON RA::Stash::GetQuerySingleThread(
    const xstring& FsDB, 
    const xstring& FsCollection, 
    const EOrder FnOrder)
{
    Begin();
    auto LoLock = SoDefault.MoMutex.NewLock();
    if (!SoDefault.MsURI)
        ThrowIt("No Default URI");
    const auto& LoClient = *SoDefault.MoClientPtr;
    if (FsDB)
        SoDefault.MoDatabase = LoClient[FsDB];
    else if (!SoDefault.MsDatabase)
        ThrowIt("No Default Database");
    if (FsCollection)
        SoDefault.MoCollection = SoDefault.MoDatabase[FsCollection];
    else if (!SoDefault.MsCollection)
        ThrowIt("No Default Collection");
    auto LoCursor = SoDefault.MoCollection.find(
        BSON::NewBuilderKVP(),
        GetFind(FnOrder)
    );
    return RA::Stash::CursorToJSONAsArray(LoCursor);
    Rescue();
}

RA::JSON RA::Stash::GetQuerySingleThread(const EOrder FnOrder)
{
    Begin();
    auto LoLock = SoDefault.MoMutex.NewLock();
    if (!SoDefault.MsURI)
        ThrowIt("No Default URI");
    const auto& LoClient = *SoDefault.MoClientPtr;
    if (!SoDefault.MsDatabase)
        ThrowIt("No Default Database");
    if (!SoDefault.MsCollection)
        ThrowIt("No Default Collection");
    auto LoCursor = SoDefault.MoCollection.find(
        BSON::NewBuilderKVP(),
        GetFind(FnOrder)
    );
    return RA::Stash::CursorToJSONAsArray(LoCursor);
    Rescue();
}

RA::JSON RA::Stash::GetNewest()
{
    Begin();
    return FindMany(1, EOrder::NewOld);
    Rescue();
}

RA::JSON RA::Stash::GetOldest()
{
    Begin();
    auto Data = GetCollection().find({}, GetNewFind(EOrder::OldNew).limit(1));
    return RA::Stash::CursorToJSON(Data);
    Rescue();
}

RA::JSON RA::Stash::FindOne(const BSON::Data& FnData)
{
    Begin();
    const auto LoJson = GetCollection().find_one(FnData);
    if (!LoJson || LoJson->length() == 0)
        return RA::JSON();
    return RA::JSON(LoJson.value());
    Rescue();
}

RA::JSON RA::Stash::FindOne(const BSON::Value& FnData)
{
    return FindOne(RA::BSON::ToData(FnData));
}

RA::JSON RA::Stash::FindOne(const BSON::Builder& FnData)
{
    Begin();
    auto LoFind = GetCollection().find_one(FnData.view());
    if (!LoFind || LoFind->length() == 0)
        return RA::JSON();
    return RA::JSON(LoFind.value());
    Rescue();
}

RA::JSON RA::Stash::FindMany(const EOrder FnOrder)
{
    Begin();
    auto Data = GetCollection().find({}, GetFind(FnOrder));
    return RA::Stash::CursorToJSON(Data);
    Rescue();
}

RA::JSON RA::Stash::FindMany(const xint FnLimit, const EOrder FnOrder)
{
    Begin();
    auto Data = GetCollection().find({}, GetNewFind(EOrder::NewOld).limit(static_cast<std::int64_t>(FnLimit)));
    auto LoJson = RA::Stash::CursorToJSON(Data);
    if (FnOrder == EOrder::OldNew && LoJson.is_array())
        std::reverse(LoJson.as_array().begin(), LoJson.as_array().end());
    return LoJson;
    Rescue();
}

RA::JSON RA::Stash::FindMany(const BSON::Data& FnData, const EOrder FnOrder)
{
    Begin();
    auto Data = GetCollection().find(FnData, GetFind(FnOrder));
    return RA::Stash::CursorToJSON(Data);
    Rescue();
}

RA::JSON RA::Stash::FindMany(const BSON::Value& FnData, const EOrder FnOrder)
{
    return FindMany(RA::BSON::ToData(FnData), FnOrder);
}

RA::JSON RA::Stash::FindMany(const BSON::Data& FnData, const xint FnLimit, const EOrder FnOrder)
{
    Begin();
    auto Data = GetCollection().find(
        FnData,
        GetNewFind(EOrder::NewOld).limit(static_cast<std::int64_t>(FnLimit))
    );
    auto LoJson = RA::Stash::CursorToJSON(Data);
    if (FnOrder == EOrder::OldNew && LoJson.is_array())
        std::reverse(LoJson.as_array().begin(), LoJson.as_array().end());
    return LoJson;
    Rescue();
}

RA::JSON RA::Stash::FindMany(const BSON::Value& FnData, const xint FnLimit, const EOrder FnOrder)
{
    return FindMany(RA::BSON::ToData(FnData), FnLimit, FnOrder);
}

// AppendDocument(BSON::Builder().extract()).extract());
RA::BSON::Builder RA::Stash::AppendDocument(const BSON::Builder& FoSource) {
    auto LoTarget = BSON::Builder();
    for (const auto& element : FoSource.view())
        LoTarget.append(BSON::KVP(std::string(element.key().data(), element.key().length()), element.get_value()));
    return LoTarget;
}

// WARNING!! NEED std::map to be auto-sorted
std::map<RA::Date, xmap<xstring, double>> RA::Stash::TimeSeriesObjToMap(const RA::JSON& FoJson)
{
    Begin();
    auto LmResults = std::map<RA::Date, xmap<xstring, double>>();
    for (const auto& item : FoJson.AsObject()) {
        const auto& LoDailyData = item.second;
        auto LmVals = xmap<xstring, double>();
        for (const auto& Pair : LoDailyData.items())
        {
            if (xstring(Pair.key()).Match(SoDateTimeRex)) // Pair.first is wchar*
                continue;
            LmVals.AddPair(
                xstring(Pair.key()).Sub(SoNumPrefixRex, ""), // precompiled; RE2 compile per element was the bottleneck
                xstring(Pair.value().dump()).ToDouble()); // << std::stod(LmVals.second.as_string());
        }
        LmResults[RA::Date(RA::ETimeZone::UTC, xstring(item.first))] = LmVals;
    }
    return LmResults;
    Rescue();
}

std::map<RA::Date, xmap<xstring, double>> RA::Stash::TimeSeriesArrToMap(const RA::JSON& FoJson)
{
    Begin();
    auto LmResults = std::map<RA::Date, xmap<xstring, double>>();
    for (const web::json::value& LoJSON : FoJson.AsArray()) 
    {
        auto LmVals = xmap<xstring, double>();
        xp<RA::Date> LoDatePtr;
        for (const auto& Pair : LoJSON.items())
        {
            if (Pair.key() == "_id")
                LoDatePtr.New(RA::ETimeZone::UTC, Pair.value().get<int64_t>());
            else if (xstring(Pair.key()).Match(SoDateTimeRex)) // Pair.first is wchar*
                continue;
            else
                LmVals.AddPair(
                    xstring(Pair.key()).Sub(SoNumPrefixRex, ""), // precompiled; RE2 compile per element was the bottleneck
                    xstring(Pair.value().dump()).ToDouble()); // << std::stod(LmVals.second.as_string());
        }
        LmResults[*LoDatePtr] = LmVals;
    }
    return LmResults;
    Rescue();
}

RA::BSON::Result::InsertMany RA::Stash::InsertMany(const xvector<BSON::Value>& FvBSON)
{
    Begin();
    return GetCollection().insert_many(FvBSON);
    Rescue();
}

RA::BSON::Result::Upsert RA::Stash::UpdateOne(const BSON::View& FoFind, const BSON::View& FoReplace)
{
    Begin();
    return GetCollection().update_one(FoFind, FoReplace);
    Rescue();
}

RA::BSON::Result::Upsert RA::Stash::UpdateMany(const BSON::View& FoFind, const BSON::View& FoReplace)
{
    Begin();
    return GetCollection().update_many(FoFind, FoReplace);
    Rescue();
}

RA::BSON::Result::Upsert RA::Stash::UpsertOne(const BSON::View& FoFilter, const BSON::Value& FoUpdate) {
    Begin();
    return GetCollection().update_one(
        FoFilter,
        BSON::NewKVP("$set", FoUpdate),
        BSON::Options{}.upsert(true)
    );
    Rescue();
}

RA::BSON::Result::Upsert RA::Stash::UpsertOne(const BSON::View& FoFilter, const BSON::Builder& FoUpdate) {
    Begin();
    return GetCollection().update_one(
        FoFilter,
        BSON::NewKVP("$set", FoUpdate),
        BSON::Options{}.upsert(true)
    );
    Rescue();
}

RA::BSON::Result::ReplaceOne RA::Stash::ReplaceOne(const BSON::View& FoFilter, const BSON::Value& FoUpdate) {
    Begin();
    return GetCollection().replace_one(
        FoFilter,
        FoUpdate.view(),
        mongocxx::options::replace{}.upsert(true)
    );
    Rescue();
}

RA::BSON::Result::ReplaceOne RA::Stash::ReplaceOne(const BSON::View& FoFilter, const BSON::Builder& FoUpdate) {
    Begin();
    return GetCollection().replace_one(
        FoFilter,
        FoUpdate.view(),
        mongocxx::options::replace{}.upsert(true)
    );
    Rescue();
}

RA::BSON::Result::UpsertMany RA::Stash::ReplaceMany(const xvector<RA::JSON>& FvJSON, const bool FbContinueOnError)
{
    xint i = 0;
    Begin();
    if (FvJSON.Size() == 0)
        return BSON::Result::UpsertMany{};
    mongocxx::options::bulk_write LoOptions;
    const auto LoOrdered = !FbContinueOnError;
    LoOptions.ordered(LoOrdered);
    auto LoBulk = GetCollection().create_bulk_write(LoOptions);
    for (auto& LoJSON : FvJSON)
    {
        const auto LoDocument = LoJSON.ToBSON();
        const auto LoIdFilter = BSON::NewKVP("_id", LoJSON.Key(L"_id").ToBSON());
        auto LoReplace = mongocxx::model::replace_one{ LoIdFilter.view(), LoDocument.view() };
        LoReplace.upsert(true);
        LoBulk.append(LoReplace);
        ++i;
    }
    auto LoResult = LoBulk.execute();
    return LoResult;
    Rescue([&]() { FvJSON[i].GetPrettyJson().Print(); });
}

RA::BSON::Result::UpsertMany RA::Stash::ReplaceMany(const RA::JSON& FvJSON, const bool FbContinueOnError)
{
    xint i = 0;
    Begin();
    if (FvJSON.Size() == 0)
        return BSON::Result::UpsertMany{};
    mongocxx::options::bulk_write LoOptions;
    const auto LoOrdered = !FbContinueOnError;
    LoOptions.ordered(LoOrdered);
    auto LoBulk = GetCollection().create_bulk_write(LoOptions);
    for (i = 0; i < FvJSON.Size(); i++)
    {
        auto& LoJSON = FvJSON.At(i);
        const auto LoDocument = LoJSON.ToBSON();
        const auto LoIdFilter = BSON::NewKVP("_id", LoJSON.Key(L"_id").As<int32>());
        auto LoReplace = mongocxx::model::replace_one{ LoIdFilter.view(), LoDocument.view() };
        LoReplace.upsert(true);
        LoBulk.append(LoReplace);
    }
    auto LoResult = LoBulk.execute();
    return LoResult;
    Rescue([&]() { FvJSON.At(i).GetPrettyJson().Print(); });
}

RA::BSON::Result::UpsertMany RA::Stash::UpsertMany(const xstring& FsReplaceKey, const xvector<RA::JSON>& FvJSON, const bool FbContinueOnError)
{
    Begin();
    if (FvJSON.Size() == 0)
        return BSON::Result::UpsertMany{};
    mongocxx::options::bulk_write LoOptions;
    const auto LoOrdered = !FbContinueOnError;
    LoOptions.ordered(LoOrdered);
    auto LoBulk = GetCollection().create_bulk_write(LoOptions);
    for (auto& LoJSON : FvJSON)
    {
        // Filter on _id: it is the unique key, so the upsert can never insert a
        // duplicate. Mongo copies the filter's equality fields into the new
        // document on insert, so no $setOnInsert is needed.
        // Serialize the JSON once, then split _id / $set from the BSON view
        // (previously: deep JSON copy + erase + three separate serializations).
        const auto LoDocument = LoJSON.ToBSON();
        auto LoFilterBuilder = BSON::Builder();
        auto LoSetBuilder = BSON::Builder();
        for (const auto& LoElem : LoDocument.view())
        {
            if (LoElem.key().compare("_id") == 0)
                LoFilterBuilder.append(BSON::KVP("_id", LoElem.get_value()));
            else
                LoSetBuilder.append(BSON::KVP(std::string(LoElem.key().data(), LoElem.key().length()), LoElem.get_value()));
        }

        auto LoUpdateBuilder = BSON::Builder();
        LoUpdateBuilder.append(BSON::KVP("$set", LoSetBuilder.view()));
        auto LoUpdate = mongocxx::model::update_one{ LoFilterBuilder.view(), LoUpdateBuilder.view() };
        LoUpdate.upsert(true);
        LoBulk.append(LoUpdate); // bulk_write::append copies the documents immediately
    }
    auto LoResult = LoBulk.execute();
    return LoResult;
    Rescue();
}

RA::BSON::Result::UpsertMany RA::Stash::UpsertMany(const xstring& FsReplaceKey, const RA::JSON& FvJSON, const bool FbContinueOnError)
{
    Begin();
    if (FvJSON.Size() == 0)
        return BSON::Result::UpsertMany{};
    mongocxx::options::bulk_write LoOptions;
    const auto LoOrdered = !FbContinueOnError;
    LoOptions.ordered(LoOrdered);
    auto LoBulk = GetCollection().create_bulk_write(LoOptions);
    for (auto& LoJSON : FvJSON)
    {
        Begin();
        // Filter on _id: it is the unique key, so the upsert can never insert a
        // duplicate. Mongo copies the filter's equality fields into the new
        // document on insert, so no $setOnInsert is needed.
        // Serialize the JSON once, then split _id / $set from the BSON view
        // (previously: deep JSON copy + erase + three separate serializations).
        const auto LoDocument = LoJSON.ToBSON();
        auto LoFilterBuilder = BSON::Builder();
        auto LoSetBuilder = BSON::Builder();
        for (const auto& LoElem : LoDocument.view())
        {
            if (LoElem.key().compare("_id") == 0)
                LoFilterBuilder.append(BSON::KVP("_id", LoElem.get_value()));
            else
                LoSetBuilder.append(BSON::KVP(std::string(LoElem.key().data(), LoElem.key().length()), LoElem.get_value()));
        }

        auto LoUpdateBuilder = BSON::Builder();
        LoUpdateBuilder.append(BSON::KVP("$set", LoSetBuilder.view()));
        auto LoReplace = mongocxx::model::update_one{ LoFilterBuilder.view(), LoUpdateBuilder.view() };
        LoReplace.upsert(true);
        LoBulk.append(LoReplace); // bulk_write::append copies the documents immediately
        Rescue([&]() { cout << "Failed to upsert \"" << LoJSON.GetPrettyJson() << "\"\n"; });
    }
    auto LoResult = LoBulk.execute();
    return LoResult;
    Rescue();
}

xmap<RA::Date::EpochTime, RA::BSON::Result::Upsert>
RA::Stash::UpsertTimeSeries(const xmap<RA::Date, xmap<xstring, double>>& FoDataMap, const xstring& FsAppend) {
    Begin();
    auto LvResults = xmap<RA::Date::EpochTime, BSON::Result::Upsert>();
    for (const auto& LmDateVec : FoDataMap) 
    {
        const auto LsTime = BSON::MakeEpochOID(LmDateVec.first.GetEpochTime());
        const auto LoFilter = BSON::NewKVP("_id", LsTime);
        auto LoInnerDocBuilder = BSON::Builder();
        LoInnerDocBuilder.append(BSON::KVP("DateTime", Cast<std::string>(LmDateVec.first.RetStr(RA::ETimeFormat::DateTime))));
        for (const auto& Pair : LmDateVec.second)
            LoInnerDocBuilder.append(BSON::KVP(Pair.first.ToStdString() + FsAppend, Pair.second));
        LvResults.AddPair(
            LmDateVec.first.GetEpochTime(),
            UpsertOne(LoFilter, LoInnerDocBuilder));
    }
    return LvResults;
    Rescue();
}

RA::BSON::Result::Delete RA::Stash::DeleteOne(const BSON::View& FnDocument)
{
    return GetCollection().delete_one(FnDocument);
}

RA::BSON::Result::Delete RA::Stash::DeleteOne(const BSON::Data& FnDocument)
{
    Begin();
    return GetCollection().delete_one(FnDocument);
    Rescue();
}

RA::BSON::Result::Delete RA::Stash::DeleteMany(const BSON::View& FnDocument)
{
    return GetCollection().delete_many(FnDocument);
}

RA::BSON::Result::Delete RA::Stash::DeleteMany(const BSON::Data& FnDocument)
{
    Begin();
    return GetCollection().delete_many(FnDocument);
    Rescue();
}


RA::JSON RA::Stash::Sort(const xstring& FoKey, const int FnDirection)
{
    Begin();
    switch (FnDirection)
    {
    case -1: return Sort(FoKey, EOrder::NewOld); // -1 means going down (dec epoch)
    case +1: return Sort(FoKey, EOrder::OldNew); // +1 means going up   (inc epoch)
    default:
        ThrowIt("Direction Must Be +/- 1");
    }
    Rescue();
}

RA::JSON RA::Stash::Sort(const xstring& FoKey, const RA::Stash::EOrder FeDirection)
{
    Begin();
    auto Cursor = GetCollection().find({}, GetFind(FeDirection));
    return RA::Stash::CursorToJSON(Cursor);
    Rescue();
}


RA::JSON RA::Stash::SortAggrigate(const xstring& FoKey, const int FnDirection)
{
    Begin();
    BSON::Pipeline Pipeline{};
    Pipeline.sort(MongoKVP(FoKey.ToStdString(), FnDirection));
    BSON::Cursor Cursor = GetCollection().aggregate(Pipeline, BSON::Aggregate{});
    return RA::Stash::CursorToJSON(Cursor);
    Rescue();
}

RA::JSON RA::Stash::Aggrigate(const BSON::Pipeline& FoPipeline)
{
    Begin();
    BSON::Cursor Cursor = GetCollection().aggregate(FoPipeline, BSON::Aggregate{});
    return RA::Stash::CursorToJSON(Cursor);
    Rescue();
}

