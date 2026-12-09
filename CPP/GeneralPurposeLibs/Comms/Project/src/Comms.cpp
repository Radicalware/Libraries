#include "Comms.h"
#include "Macros.h"
#include <bson/bson.h>
#include <mutex>
#include <algorithm>
#include <stdexcept>

#include "CURL/CURL.h"

namespace RA
{
    Comms::Comms()
    {
        Begin();

        MoCurlPtr = curl_easy_init();

        if (!MoCurlPtr)
        {
            throw std::runtime_error(
                "curl_easy_init failed");
        }

        Rescue();
    }

    Comms::~Comms()
    {
        if (MoCurlPtr)
        {
            curl_easy_cleanup(
                MoCurlPtr);
        }
    }

    void Comms::SetTimeout(
        long FnSeconds)
    {
        Begin();

        MnTimeoutSeconds = FnSeconds;

        Rescue();
    }

    void Comms::SetUserAgent(
        const xstring& FsUserAgent)
    {
        Begin();

        MsUserAgent = FsUserAgent;

        Rescue();
    }

    void Comms::SetDefaultHeaders(
        const xmap<xstring, xstring>& FmHeaders)
    {
        Begin();

        MmDefaultHeaders = FmHeaders;

        Rescue();
    }

    void Comms::AddDefaultHeader(
        const xstring& FsKey,
        const xstring& FsValue)
    {
        Begin();

        MmDefaultHeaders[FsKey] = FsValue;

        Rescue();
    }

    HttpResponse Comms::GetRequest(
        const xstring& FsUrl,
        const xmap<xstring, xstring>& FmHeaders)
    {
        Begin();

        return SendXRequest(
            FsUrl,
            "GET",
            "",
            FmHeaders);

        Rescue();
    }

    HttpResponse Comms::PostRequest(
        const xstring& FsUrl,
        const xstring& FsBody,
        const xmap<xstring, xstring>& FmHeaders)
    {
        Begin();

        return SendXRequest(
            FsUrl,
            "POST",
            FsBody,
            FmHeaders);

        Rescue();
    }

    HttpResponse Comms::PutRequest(
        const xstring& FsUrl,
        const xstring& FsBody,
        const xmap<xstring, xstring>& FmHeaders)
    {
        Begin();

        return SendXRequest(
            FsUrl,
            "PUT",
            FsBody,
            FmHeaders);

        Rescue();
    }

    HttpResponse Comms::DeleteRequest(
        const xstring& FsUrl,
        const xmap<xstring, xstring>& FmHeaders)
    {
        Begin();

        return SendXRequest(
            FsUrl,
            "DELETE",
            "",
            FmHeaders);

        Rescue();
    }

    xint Comms::WriteCallback(
        void* FoContentsPtr,
        xint FnSize,
        xint FnCount,
        void* FoUserDataPtr)
    {
        auto* LoResponsePtr =
            static_cast<xstring*>(
                FoUserDataPtr);

        const xint LnBytes =
            FnSize * FnCount;

        LoResponsePtr->append(
            static_cast<char*>(
                FoContentsPtr),
            LnBytes);

        return LnBytes;
    }

    HttpResponse Comms::SendXRequest(
        const xstring& FsUrl,
        const xstring& FsMethod,
        const xstring& FsBody,
        const xmap<xstring, xstring>& FmHeaders)
    {
        Begin();

        if (!MoCurlPtr)
        {
            throw std::runtime_error(
                "CURL handle is null");
        }

        HttpResponse LoResponse;

        curl_easy_reset(
            MoCurlPtr);

        curl_easy_setopt(
            MoCurlPtr,
            CURLOPT_URL,
            FsUrl.c_str());

        curl_easy_setopt(
            MoCurlPtr,
            CURLOPT_TIMEOUT,
            MnTimeoutSeconds);

        curl_easy_setopt(
            MoCurlPtr,
            CURLOPT_WRITEFUNCTION,
            &Comms::WriteCallback);

        curl_easy_setopt(
            MoCurlPtr,
            CURLOPT_WRITEDATA,
            &LoResponse.MsBody);

        curl_easy_setopt(
            MoCurlPtr,
            CURLOPT_USERAGENT,
            MsUserAgent.c_str());

        curl_easy_setopt(
            MoCurlPtr,
            CURLOPT_ACCEPT_ENCODING,
            "");

        struct curl_slist* LoHeadersPtr =
            nullptr;

        auto LmHeaders = MmDefaultHeaders;

        for (const auto& [LsKey, LsValue] : FmHeaders)
        {
            LmHeaders[LsKey] = LsValue;
        }

        for (const auto& [LsKey, LsValue] : LmHeaders)
        {
            xstring LsHeader =
                LsKey + ": " + LsValue;

            LoHeadersPtr =
                curl_slist_append(
                    LoHeadersPtr,
                    LsHeader.c_str());
        }

        if (LoHeadersPtr)
        {
            curl_easy_setopt(
                MoCurlPtr,
                CURLOPT_HTTPHEADER,
                LoHeadersPtr);
        }

        if (FsMethod == "POST")
        {
            curl_easy_setopt(
                MoCurlPtr,
                CURLOPT_POST,
                1L);

            curl_easy_setopt(
                MoCurlPtr,
                CURLOPT_POSTFIELDS,
                FsBody.c_str());
        }
        else if (FsMethod != "GET")
        {
            curl_easy_setopt(
                MoCurlPtr,
                CURLOPT_CUSTOMREQUEST,
                FsMethod.c_str());

            if (!FsBody.empty())
            {
                curl_easy_setopt(
                    MoCurlPtr,
                    CURLOPT_POSTFIELDS,
                    FsBody.c_str());
            }
        }

        const auto LeResult =
            curl_easy_perform(
                MoCurlPtr);

        if (LeResult != CURLE_OK)
        {
            if (LoHeadersPtr)
            {
                curl_slist_free_all(
                    LoHeadersPtr);
            }

            throw std::runtime_error(
                curl_easy_strerror(
                    LeResult));
        }

        curl_easy_getinfo(
            MoCurlPtr,
            CURLINFO_RESPONSE_CODE,
            &LoResponse.MnStatusCode);

        if (LoHeadersPtr)
        {
            curl_slist_free_all(
                LoHeadersPtr);
        }

        return LoResponse;

        Rescue();
    }
}