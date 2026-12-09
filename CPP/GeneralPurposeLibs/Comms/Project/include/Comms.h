#pragma once

#include "JSON.h" // Include First
#include "Stash.h"
#include "xstring.h"
#include "xmap.h"
#include "Date.h"
#include "re2/re2.h"

#include "CURL/CURL.h"

namespace RA
{
    struct EXI HttpResponse
    {
        long MnStatusCode = 0;
        xstring MsBody;
    };

    class EXI Comms
    {
    public:
        Comms();
        ~Comms();

        void SetTimeout(long FnSeconds);
        void SetUserAgent(const xstring& FsUserAgent);

        void SetDefaultHeaders(
            const xmap<xstring, xstring>& FmHeaders);

        void AddDefaultHeader(
            const xstring& FsKey,
            const xstring& FsValue);

        HttpResponse GetRequest(
            const xstring& FsUrl,
            const xmap<xstring, xstring>& FmHeaders = {});

        HttpResponse PostRequest(
            const xstring& FsUrl,
            const xstring& FsBody,
            const xmap<xstring, xstring>& FmHeaders = {});

        HttpResponse PutRequest(
            const xstring& FsUrl,
            const xstring& FsBody,
            const xmap<xstring, xstring>& FmHeaders = {});

        HttpResponse DeleteRequest(
            const xstring& FsUrl,
            const xmap<xstring, xstring>& FmHeaders = {});

    private:
        static xint WriteCallback(
            void* FoContentsPtr,
            xint FnSize,
            xint FnCount,
            void* FoUserDataPtr);

        HttpResponse SendXRequest(
            const xstring& FsUrl,
            const xstring& FsMethod,
            const xstring& FsBody,
            const xmap<xstring, xstring>& FmHeaders);

    private:
        CURL* MoCurlPtr = nullptr;
        long MnTimeoutSeconds = 30;
        xstring MsUserAgent = "RA Comms";
        xmap<xstring, xstring> MmDefaultHeaders;
    };
}