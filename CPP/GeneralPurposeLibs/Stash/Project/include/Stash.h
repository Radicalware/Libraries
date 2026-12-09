#pragma once

#include "JSON.h" // Include First
#include "xstring.h"
#include "xmap.h"
#include "Date.h"
#include "re2/re2.h"

#include <mongocxx/instance.hpp>
#include <mongocxx/pool.hpp>
#include <mongocxx/uri.hpp>
#include <optional>
#include <mutex>

#define MongoModDoc(__DOC__) RA::BSON::Start{} << __DOC__ << RA::BSON::OpenDoc
#define MongoSetter()        RA::BSON::Start{} << "$set" << RA::BSON::OpenDoc

namespace Mongo
{
    using Instance   = mongocxx::instance;
    using URI        = mongocxx::uri;
    using Client     = mongocxx::client;
    using Database   = mongocxx::database;
    using Collection = mongocxx::collection;
    using Pool       = mongocxx::pool;
    using Entry      = mongocxx::v_noabi::pool::entry;
    using Find       = mongocxx::v_noabi::options::find;
};


// Mongo Hierarchy: 
//      Mongo::Instance -> 
//      Mongo::Database -> 
//      Mongo::Collection

namespace RA
{
    class Stash : RA::MutexHandler
    {
        ISC re2::RE2 SoDateTimeRex = R"(^.*(_id|Epoch|Date|DateTime|Time).*$)";
        ISC re2::RE2 SoNumPrefixRex = R"(^\d+\. )"; // compiled once; RE2 matching is thread-safe

    public:
        enum class EOrder
        {
            NewOld = -1, // Newest first (descending order)
            OldNew =  1  // Oldest first (ascending order)
        };
        struct Handle
        {
            std::optional<Mongo::Entry> MoClientPtr;

            std::thread::id   MnID;
            xstring           MsDatabase;
            xstring           MsCollection;

            Mongo::Database   MoDatabase;
            Mongo::Collection MoCollection;

            Mongo::Client& GetClient() const;
            void SetDatabase(const xstring& FsDatabase);
            void SetCollection(const xstring& FsCollection);
            void Destroy();
            ~Handle();
        };

        Stash(const xstring& URL = "mongodb://localhost:27017/?directConnection=true", const xint FnMaxPoolSize = 0);
        Stash(const Stash& Other);
        Stash(Stash&& Other) noexcept;
        ~Stash();
        static void ShutdownServerPools();

        void operator=(const Stash& Other);
        void operator=(Stash&& Other) noexcept;

        bool    BxHandled() const;
        static auto GetHandle()->Handle&;
        static auto GetHandlePtr()->xp<Handle>;
        void    SetDefaultThreadDatabase(const xstring& FsDatabase);
        void    SetDefaultThreadCollection(const xstring& FsCollection);
        void    SetUniqueIndex(const xstring& Key = "_id", const bool FbAscending = true);

        Mongo::Database&   GetDatabase();
        Mongo::Collection& GetCollection();
        bool               BxCollection(const xstring& FsCollection);
        void               DropCollection();
        void               EraseCollection();

        BSON::Result::InsertOne  operator<<(const BSON::Value& FoView);
        BSON::Result::InsertOne  operator<<(const xstring& FoJsonStr);
       
        static RA::JSON CursorToJSON(BSON::Cursor& FoCursor);
        static RA::JSON CursorToJSONAsArray(BSON::Cursor& FoCursor);
        RA::JSON ToJSON(const EOrder FnOrder = EOrder::NewOld);

        template<typename K, typename V>
        xint Count(const K& FxKey, const V& FxValue);

        template<typename K, typename V>
        RA::JSON Match(const K& FxKey, const V& FxValue);

        template<typename... Keys>
        bool     Has(const BSON::Data& FnData, Keys&&... FxKeys);

        bool BxHasDatabaseCollection(const xstring& FsDatabase, const xstring& FsCollection);
        bool BxHasDatabaseCollectionSingleThread(const xstring& FsDatabase, const xstring& FsCollection);

        RA::JSON GetQuerySingleThread(
            const xstring& FsDB = "",
            const xstring& FsCollection = "",
            const EOrder FnOrder = EOrder::NewOld);
        RA::JSON GetQuerySingleThread(
            const EOrder FnOrder = EOrder::NewOld);

        RA::JSON GetNewest();
        RA::JSON GetOldest();

        RA::JSON FindOne(const BSON::Data& FnData);
        RA::JSON FindOne(const BSON::Value& FnData);
        RA::JSON FindOne(const BSON::Builder& FnData);

        RA::JSON FindMany(const EOrder FnOrder = EOrder::NewOld);
        RA::JSON FindMany(const xint FnLimit, const EOrder FnOrder = EOrder::NewOld);
        RA::JSON FindMany(const BSON::Data& FnData, const EOrder FnOrder = EOrder::NewOld);
        RA::JSON FindMany(const BSON::Value& FnData, const EOrder FnOrder = EOrder::NewOld);
        RA::JSON FindMany(const BSON::Data& FnData, const xint FnLimit, const EOrder FnOrder = EOrder::NewOld);
        RA::JSON FindMany(const BSON::Value& FnData, const xint FnLimit, const EOrder FnOrder = EOrder::NewOld);

        static BSON::Builder AppendDocument(const BSON::Builder& FoSource);
        static std::map<RA::Date, xmap<xstring, double>> TimeSeriesObjToMap(const RA::JSON& FoJson);
        static std::map<RA::Date, xmap<xstring, double>> TimeSeriesArrToMap(const RA::JSON& FoJson);

        BSON::Result::InsertOne  InsertOne(const BSON::Value& FvBSON) { return The << FvBSON; }
        BSON::Result::InsertOne  InsertOne(const xstring& FoJsonStr)  { return The << FoJsonStr; }
        BSON::Result::InsertMany InsertMany(const xvector<BSON::Value>& FvBSON);

        BSON::Result::Upsert UpdateOne (const BSON::View& FoFind, const BSON::View& FoReplace);
        BSON::Result::Upsert UpdateMany(const BSON::View& FoFind, const BSON::View& FoReplace);

        BSON::Result::Upsert UpsertOne(const BSON::View& FoFilter, const BSON::Value& FoUpdate);
        BSON::Result::Upsert UpsertOne(const BSON::View& FoFilter, const BSON::Builder& FoUpdate);
        BSON::Result::ReplaceOne ReplaceOne(const BSON::View& FoFilter, const BSON::Value& FoUpdate);
        BSON::Result::ReplaceOne ReplaceOne(const BSON::View& FoFilter, const BSON::Builder& FoUpdate);
        BSON::Result::UpsertMany ReplaceMany(const xvector<RA::JSON>& FvJSON, const bool FbContinueOnError);
        BSON::Result::UpsertMany ReplaceMany(const RA::JSON& FvJSON, const bool FbContinueOnError);
        BSON::Result::UpsertMany UpsertMany(const xstring& FsReplaceKey, const xvector<RA::JSON>& FvJSON, const bool FbContinueOnError);
        BSON::Result::UpsertMany UpsertMany(const xstring& FsReplaceKey, const RA::JSON& FvJSON, const bool FbContinueOnError);

        xmap<RA::Date::EpochTime, BSON::Result::Upsert>
            UpsertTimeSeries(const xmap<RA::Date, xmap<xstring, double>>& FoDataMap, const xstring& FsAppend = "");

        BSON::Result::Delete DeleteOne(const BSON::View& FnDocument);
        BSON::Result::Delete DeleteOne(const BSON::Data& FnDocument);

        BSON::Result::Delete DeleteMany(const BSON::View& FnDocument);
        BSON::Result::Delete DeleteMany(const BSON::Data& FnDocument);

        RA::JSON Sort(const xstring& FoKey, const int FnDirection);
        RA::JSON Sort(const xstring& FoKey, const RA::Stash::EOrder FeDirection);
        RA::JSON SortAggrigate(const xstring& FoKey, const int FnDirection);
        RA::JSON Aggrigate(const BSON::Pipeline& FoPipeline);

    private:
        struct SingleThreadStruct
        {
            RA::MutexHandler MoMutex;
            xp<mongocxx::client> MoClientPtr;
            xstring MsURI;
            xstring MsDatabase;
            xstring MsCollection;
            Mongo::Database MoDatabase;
            Mongo::Collection MoCollection;
        };
        IS SingleThreadStruct SoDefault;

        std::thread::id MoID;
        xstring MsURL;
        xstring MsThreadDB;
        xstring MsThreadCollection;
        IS xint SnMaxMongoPoolSize = 512;

        IS xmap<xstring, Mongo::URI>      SmURI;
        IS xmap<xstring, xp<Mongo::Pool>> SmServerPool;
    public:
        ISC std::thread::id SoParentThreadID = std::this_thread::get_id();
        IS xmap<std::thread::id, std::weak_ptr<Handle>> SmThreadIDHandle;
        xp<Handle> NewHandle(const xstring& FsDatabase = "", const xstring& FsCollection = "");
        void ReAssertHandle(xp<Handle>& FoHandlePtr);
        IS void DeleteHandle(std::thread::id FnThreadID)
        {
            auto LoLock = SmThreadIDHandle.NewLock();
            SmThreadIDHandle.Remove(FnThreadID);
        }
        void DeleteDatabase(const xstring& FsDatabase);
        xvector<xstring> GetDatabaseNames();

        SC xstring& GetThreadDbName();
        SC xstring& GetThreadCollectionName();
        SC xint     GetThreadDocumentCount();
        static auto GetThreadDbCollectionNames() -> std::tuple<xstring, xstring>;

        ISC Mongo::Find SoFindNewOld = Mongo::Find{}.sort(BSON::NewKVP("_id", -1));
        ISC Mongo::Find SoFindOldNew = Mongo::Find{}.sort(BSON::NewKVP("_id", 1));
        ISC Mongo::Find& GetFind(const EOrder FnOrder) {
            return (FnOrder == EOrder::NewOld) ? SoFindNewOld : SoFindOldNew;
        }
        IS  Mongo::Find  GetNewFind(const EOrder FnOrder) { return GetFind(FnOrder); }
    };
}


template<typename K, typename V>
inline xint RA::Stash::Count(const K& FxKey, const V& FxValue)
{
    Begin();
    // count_documents runs server-side; no documents are transferred or iterated
    const auto LoFilter = BSON::NewKVP(FxKey, FxValue);
    return static_cast<xint>(GetCollection().count_documents(LoFilter.view()));
    Rescue();
}

template<typename K, typename V>
inline RA::JSON RA::Stash::Match(const K& FxKey, const V& FxValue)
{
    Begin();
    BSON::Pipeline Pipeline{};
    Pipeline.match(BSON::NewKVP(FxKey, FxValue));
    BSON::Cursor Cursor = GetCollection().aggregate(Pipeline, BSON::Aggregate{});
    return RA::Stash::CursorToJSON(Cursor);
    Rescue();
}

template<typename ...Keys>
inline bool RA::Stash::Has(const BSON::Data& FnData, Keys&& ...FxKeys)
{
    Begin();
    if constexpr (sizeof...(Keys) == 0)
    {
        // Existence check only: count server-side with limit(1) instead of pulling the document
        return GetCollection().count_documents(FnData, mongocxx::options::count{}.limit(1)) > 0;
    }
    else
    {
        const auto LoFound = GetCollection().find_one(FnData); // find_one is non-const
        if (!LoFound)
            return false;
        return RA::JSON(LoFound.value()).Has(std::forward<Keys>(FxKeys)...);
    }
    Rescue();
}
