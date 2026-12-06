#pragma once

// Copyright[2021][Joel Leagues aka Scourge] under the Apache V2 Licence

#ifndef __THE__
#define __THE__
#define The  (*this)
#endif

// #include "vcruntime.h"

#include <iostream>
#include <type_traits>
#include <math.h>
#include <functional>
#include <vcruntime.h>
#include <typeinfo>
#include <string>
#include <exception>
#include <print>
#include <utility>


#if _HAS_CXX20
#define CXX20 1
#endif

template<typename K, typename V>
using kvps = std::pair<K, V>; // used like xmap{kvps { "x", 800 }, { "y", 500 }, { "z", 200 } }

using std::cout;
using std::wcout;
using std::endl;

#ifdef _WIN32
#define __CLASS__  __FUNCTION__
#else
#define __CLASS__  __PRETTY_FUNCTION__
#endif

#ifndef _xint_
#define _xint_
typedef          short int int8;
typedef unsigned short int uint8;
typedef unsigned int       uint32;
typedef unsigned long long uint64;
typedef          int       int32;
typedef          long long int64;
typedef size_t             xint; // extended int
typedef long long          sint; // signed   int
typedef long double        xdbl; // extended double
typedef      double         dbl; //          double
#endif


#if (defined(_WIN32) || defined(WIN32) || defined(_WIN64) || defined(WIN64))
    #define BxWindows 1
    #define WIN32_LEAN_AND_MEAN
    
    #ifdef DLL_EXPORT
       #define EXI __declspec(dllexport)
    #else
       #define EXI __declspec(dllimport)
    #endif
#else
    #define BxNix 1
    #define EXI
#endif


#ifdef _DEBUG
#undef BxDebug
#undef BxRelease
#define BxDebug 1
#define BxRelease 0
#else
#undef BxDebug
#undef BxRelease
#define BxRelease 1
#define BxDebug 0
#endif

#define MAX(_LEFT_, _RIGHT_) ((_LEFT_ > _RIGHT_) ? _LEFT_ :  _RIGHT_)
#define MIN(_LEFT_, _RIGHT_) ((_LEFT_ < _RIGHT_) ? _LEFT_ :  _RIGHT_)
#define BxBothPosOrNeg(_LEFT_, _RIGHT_)    ((_LEFT_ < 0 && _RIGHT_ < 0) || (!(_LEFT_ < 0)) && (!(_RIGHT_ < 0)))
#define BxBothAbsPosOrNeg(_LEFT_, _RIGHT_) ((_LEFT_ < 0 && _RIGHT_ < 0) ||   (_LEFT_ > 0   &&   _RIGHT_ > 0))
#define BxBothOverUnder1(_LEFT_, _RIGHT_)  ((_LEFT_ < 1 && _RIGHT_ < 1) || (!(_LEFT_ < 1)) && (!(_RIGHT_ < 1)))

#define istatic inline static
#define VIR virtual
// Runtime Inline
#define RIN inline
// Const INline
#define CIN inline constexpr
// ConST
#define CST const
// Const VARiable
#define cvar const auto
// Non-Const VARiable
#define nvar auto

#define ISC  inline static const
#define IS   inline static
#define SC   static const
#define IC   inline const

#define BxIsNotZero(__NUM__) (bool(__NUM__ > 0 || __NUM__ < 0))
#define BxIsZero(__NUM__) (bool(!(BxIsNotZero(__NUM__))))
#define BxPos(_NUM_) (!(_NUM_ < 0))
#define BxIsRealNum(__NUM__) (!(isnan(__NUM__) || isinf(__NUM__)))
#define BxIsRealNumNotZero(__NUM__) (BxIsNotZero(__NUM__) && !(isnan(__NUM__) || isinf(__NUM__)))
#define GetRealNumOrZero(__NUM__) ((BxIsRealNum(__NUM__)) ? __NUM__ : 0)
#define GetRealNumOrOne(__NUM__)  ((BxIsRealNum(__NUM__)) ? __NUM__ : 1)
#define GetPosNumOrOne(__NUM__)   ((__NUM__ > 0) ? __NUM__ : 1)

#define III(__MEM_FUNC__, __RET__) __RET__ __MEM_FUNC__
#define TTT template<typename T>
#define TT1 template<typename T1>
#define TT2 template<typename T1, typename T2>
#define TT3 template<typename T1, typename T2, typename T3>

#define DefaultConstruct(_ClassName_) \
    _ClassName_() = default; \
    _ClassName_(const _ClassName_&) = default; \
    _ClassName_(_ClassName_&&) = default; \
    _ClassName_& operator=(const _ClassName_&) = default; \
    _ClassName_& operator=(_ClassName_&&) = default;

#define NoCopyConstructors(_ClassName_) \
    _ClassName_(_ClassName_&&) = delete; \
    void operator=(_ClassName_&&) = delete; \
    _ClassName_(const _ClassName_&) = delete; \
    void operator=(const _ClassName_&) = delete;

// -----------------------------------------------------------------------------------------------------------------------------
// --- MULTI-ARGUMENT FUNCTION HANDLING
// Based on the work of "Rian Quinn" on Stack Overflow

#ifndef __MULTI_ARG_HANDLING
#define __MULTI_ARG_HANDLING

#define _my_BUGFX(x) x

#define _my_RSEQN() 9,8,7,6,5,4,3,2,1,0
#define _my_ARGSN(_1,_2,_3,_4,_5,_6,_7,_8,_9,_10,N,...) N
#define _my_NARG1(...) _my_BUGFX(_my_ARGSN(__VA_ARGS__))
#define _my_NARG2(...) _my_BUGFX(_my_NARG1(__VA_ARGS__,_my_RSEQN()))

#define _my_FUNC2(name,n) name ## n
#define _my_FUNC1(name,n)   _my_FUNC2(name,n)
#define GET_MACRO(__CLASS__,...) _my_FUNC1(__CLASS__,_my_BUGFX(_my_NARG2(__VA_ARGS__))) (__VA_ARGS__)

#endif // !__MULTI_ARG_HANDLING

// -----------------------------------------------------------------------------------------------------------------------------
// SFINE Helpers

// Mods
#define RemovePtr(_TempObj_)                typename std::remove_pointer<_TempObj_>::type
#define RemoveRef(_TempObj_)                typename std::remove_reference<_TempObj_>::type
#define RemoveExt(_TempObj_)                typename std::remove_extent<_TempObj_>::type
#define RemoveAllExts(_TempObj_)            typename std::remove_all_extents<_TempObj_>::type
#define RemoveConst(_TempObj_)              typename std::remove_const<_TempObj_>::type
#define RemoveTypeQualifiers(_TempObj_)     RemoveConst(RemoveRef(RemovePtr(_TempObj_)))

// Misc
#define BxSameType(_TempObj_, _Comparison_) std::is_same<RemoveTypeQualifiers(_TempObj_), RemoveTypeQualifiers(_Comparison_)>::value
#define BxType(_Var_, _Type_)               BxSameType(RemoveTypeQualifiers(std::decay_t<decltype(_Var_)>), _Type_)
#define BxMutexPtr(_TempObj_)               std::is_same<_TempObj_, RA::SharedPtr<RA::Mutex>>::value
#define BxSharedPtr(_TempObj_)              RA::IsTypeSharedPtr<_TempObj_>()
#define NotSharedPtr(_TempObj_)             RA::NotTypeSharedPtr<_TempObj_>()

#define EnableIfSameType(_TempObj_, _Comparison_) typename std::enable_if<BxSameType(_TempObj_, _Comparison_), int>::type
// Example: where you want typename B to be a bool and not an int
// Header => template<typename B, EnableIfSameType(B, bool) = 0>
// Source => template<typename B, EnableIfSameType(B, bool) N 


// Get Configs
#define GetRankCount(_TempObj_)             std::rank<_TempObj_>::value
#define GetVarSize(_TempObj_)               std::alignment_of<_TempObj_>::value

#define EnableIf(_Condition_)  std::enable_if_t<_Condition_>

// Standard Types
#define BxClass(_TempObj_)                  (std::is_class<RemoveTypeQualifiers(_TempObj_)>::value)
#define BxObjectSTD(_TempObj_)              (std::is_object<RemoveTypeQualifiers(_TempObj_)>::value && !std::is_invocable<RemoveTypeQualifiers(_TempObj_)>::value)
#define BxPointer(_TempObj_)                std::is_pointer<_TempObj_>::value
#define BxReference(_TempObj_)              std::is_reference<_TempObj_>::value
#define BxFundamental(_TempObj_)            std::is_fundamental<RemoveTypeQualifiers(_TempObj_)>::value
#define BxArithmetic(_TempObj_)             std::is_arithmetic<RemoveTypeQualifiers(_TempObj_)>::value
#define BxSigned(_TempObj_)                 std::is_signed<RemoveTypeQualifiers(_TempObj_)>::value
#define BxUnsigned(_TempObj_)               std::is_unsigned<RemoveTypeQualifiers(_TempObj_)>::value
#define BxInvocableVA(_Function_, _Args_)   std::is_invocable<RemoveTypeQualifiers(_Function_), _Args_...>::value
#define BxInvocable(_Function_)             std::is_invocable<RemoveTypeQualifiers(_Function_)>::value

#define BxConstructible(_TempObj_)          std::is_constructible<RemoveTypeQualifiers(_TempObj_)>::value
#define BxPolymorphic(_TempObj_)            std::is_polymorphic<RemoveTypeQualifiers(_TempObj_)>::value
#define BxDefaultConstructable(_TempObj_)   std::is_default_constructible<RemoveTypeQualifiers(_TempObj_)>::value
#define BxCopyAssignable(_TempObj_)         std::is_copy_assignable<RemoveTypeQualifiers(_TempObj_)>::value
#define BxTrivial(_TempObj_)                std::is_trivial<RemoveTypeQualifiers(_TempObj_)>::value
#define BxCompound(_TempObj_)               std::is_compound<RemoveTypeQualifiers(_TempObj_)>::value
#define BxArray(_TempObj_)                  std::is_array<RemoveTypeQualifiers(_TempObj_)>::value
#define BxUnboundedArray(_TempObj_)         std::is_unbounded_array<RemoveTypeQualifiers(_TempObj_)>::value
#define BxVolatile(_TempObj_)               std::is_volatile<_TempObj_>::value
#define BxStandardLayout(_TempObj_)         std::is_standard_layout<RemoveTypeQualifiers(_TempObj_)>::value
#define BxDestructable(_TempObj_)           std::is_destructible<RemoveTypeQualifiers(_TempObj_)>::value
#define BxScalar(_TempObj_)                 std::is_scalar<RemoveTypeQualifiers(_TempObj_)>::value
#define BxAggregate(_TempObj_)              std::is_aggregate<RemoveTypeQualifiers(_TempObj_)>::value


#define BxSimple(__TempObj__) \
       std::is_trivially_copyable_v<__TempObj__> \
    && std::is_copy_constructible_v<__TempObj__> \
    && std::is_move_constructible_v<__TempObj__> \
    && std::is_copy_assignable_v<__TempObj__> \
    && std::is_move_assignable_v<__TempObj__>

// Function
#define _InvocableReq_(_Function_) ((BxTrivial(_Function_) &&  BxCopyAssignable(_Function_) &&  BxConstructible(_Function_)) || \
                                   (!BxTrivial(_Function_) && !BxCopyAssignable(_Function_) && !BxConstructible(_Function_)) || \
                                   ( BxTrivial(_Function_) &&  BxCopyAssignable(_Function_) && !BxConstructible(_Function_)))

#define BxFunctionVA(_Function_, _Args_)    std::is_invocable<_Function_, _Args_...>::value
#define BxFunction(_Function_) \
    ((BxInvocable(_Function_) && _InvocableReq_(_Function_)) && !BxAggregate(_Function_) || (_InvocableReq_(_Function_) && !BxAggregate(_Function_)))

#define BxObject(_Object_) !BxFunction(_Object_) && !BxArithmetic(_Object_)

#define BxBasicFunction(_TempObj_) std::is_function<_TempObj_>::value

// Types
#define TypeIfFunction(_RET_, _Function_)  typename std::enable_if<BxFunction(_Function_), _RET_>::type
#define TypeIfObject(_RET_, _Object_)      typename std::enable_if<BxObject(_Object_), _RET_>::type
#define TypeIfFundamental(_RET_, _Object_) typename std::enable_if<BxFundamental(_Object_), _RET_>::type
#define TypeIfArithmetic(_RET_, _Object_) typename std::enable_if<BxArithmetic(_Object_), _RET_>::type
#define RetIfTrue(_RET_, _Condition_)      typename std::enable_if<_Condition_, _RET_>::type
//
#define UsingFunction(_RET_)    TypeIfFunction(_RET_, F)
#define UsingObject(_RET_)      TypeIfObject(_RET_, O)
#define UsingFundamental(_RET_) TypeIfFundamental(_RET_, N)
#define UsingArithmetic(_RET_)  TypeIfArithmetic(_RET_, N)

namespace RA
{
    template<typename O>
    void PrintAttributes(O&& Obj)
    {
        std::cout << "Is Function       : " << BxFunction(O) << std::endl;
        std::cout << "Is Invocable      : " << BxInvocable(O) << std::endl;
        std::cout << "Is Aggregate      : " << BxAggregate(O) << std::endl;
        std::cout << "Is Trivial        : " << BxTrivial(O) << std::endl;
        std::cout << "Is CopyAssignable : " << BxCopyAssignable(O) << std::endl;
        std::cout << "Is Constructible  : " << BxConstructible(O) << std::endl;
        std::cout << '\n';
    }
}

namespace RA
{
    namespace TestAttribute
    {
        template<typename F, typename ...A>
        typename std::enable_if<BxFunction(F), void>::type      Function1(F&& Function, A&& ...Args) {}
        template<typename F, typename ...A>
        typename std::enable_if<!BxFunction(F), void>::type     Function1(F&& Function, A&& ...Args) {}
        template<typename O, typename ...A>
        typename std::enable_if<BxObject(O), void>::type        Object1(O& FnObj, A&& ...Args) {}
        template<typename O, typename ...A>
        typename std::enable_if<!BxObject(O), void>::type       Object1(O& FnObj, A&& ...Args) {}
        template<typename F, typename ...A>
        typename std::enable_if<BxInvocable(F), void>::type     Invocable1(F&& Function, A&& ...Args) {}
        template<typename F, typename ...A>
        typename std::enable_if<!BxInvocable(F), void>::type    Invocable1(F&& Function, A&& ...Args) {}
        template<typename F, typename ...A>
        typename std::enable_if<_InvocableReq_(F), void>::type  InvocReq1(F&& Function, A&& ...Args) {}
        template<typename F, typename ...A>
        typename std::enable_if<!_InvocableReq_(F), void>::type InvocReq1(F&& Function, A&& ...Args) {}
        template<typename F, typename ...A>
        typename std::enable_if<BxAggregate(F), void>::type     Aggrigate1(F&& Function, A&& ...Args) {}
        template<typename F, typename ...A>
        typename std::enable_if<!BxAggregate(F), void>::type    Aggrigate1(F&& Function, A&& ...Args) {}
        template<typename F, typename ...A>
        typename std::enable_if<BxTrivial(F), void>::type       Trivial1(F&& Function, A&& ...Args) {}
        template<typename F, typename ...A>
        typename std::enable_if<!BxTrivial(F), void>::type      Trivial1(F&& Function, A&& ...Args) {}
        template<typename F, typename ...A>
        typename std::enable_if<BxCopyAssignable(F), void>::type    CopyAssignable1(F&& Function, A&& ...Args) {}
        template<typename F, typename ...A>
        typename std::enable_if<!BxCopyAssignable(F), void>::type   CopyAssignable1(F&& Function, A&& ...Args) {}
        template<typename F, typename ...A>
        typename std::enable_if<BxConstructible(F), void>::type     Constructible1(F&& Function, A&& ...Args) {}
        template<typename F, typename ...A>
        typename std::enable_if<!BxConstructible(F), void>::type    Constructible1(F&& Function, A&& ...Args) {}

        template<typename O, typename F, typename ...A>
        typename std::enable_if<BxFunction(F), void>::type      Function2(O& FnObj, F&& Function, A&& ...Args) {}
        template<typename O, typename F, typename ...A>
        typename std::enable_if<!BxFunction(F), void>::type     Function2(O& FnObj, F&& Function, A&& ...Args) {}
        template<typename O, typename F, typename ...A>
        typename std::enable_if<BxObject(O), void>::type        Object2(O& FnObj, F&& Function, A&& ...Args) {}
        template<typename O, typename F, typename ...A>
        typename std::enable_if<!BxObject(O), void>::type       Object2(O& FnObj, F&& Function, A&& ...Args) {}
        template<typename O, typename F, typename ...A>
        typename std::enable_if<BxInvocable(F), void>::type     Invocable2(O& FnObj, F&& Function, A&& ...Args) {}
        template<typename O, typename F, typename ...A>
        typename std::enable_if<!BxInvocable(F), void>::type    Invocable2(O& FnObj, F&& Function, A&& ...Args) {}
        template<typename O, typename F, typename ...A>
        typename std::enable_if<_InvocableReq_(F), void>::type  InvocReq2(O& FnObj, F&& Function, A&& ...Args) {}
        template<typename O, typename F, typename ...A>
        typename std::enable_if<!_InvocableReq_(F), void>::type InvocReq2(O& FnObj, F&& Function, A&& ...Args) {}
        template<typename O, typename F, typename ...A>
        typename std::enable_if<BxAggregate(F), void>::type     Aggrigate2(O& FnObj, F&& Function, A&& ...Args) {}
        template<typename O, typename F, typename ...A>
        typename std::enable_if<!BxAggregate(F), void>::type    Aggrigate2(O& FnObj, F&& Function, A&& ...Args) {}
    }
}

// SFINE Helpers
// -----------------------------------------------------------------------------------------------------------------------------
// Memory Managment: New, Renew and Delete

#define NewObjPtr(...) GET_MACRO(NewObjPtr, void(), __VA_ARGS__)
#define NewObjPtr2(VD, __VARNAME__, __EXPR__) \
    auto* __VARNAME__##Ptr = new __EXPR__; \
    auto& __VARNAME__ = *__VARNAME__##Ptr;

#define ReNewObjPtr(...) GET_MACRO(ReNewObjPtr, void(), __VA_ARGS__)
//#define ReNewObjPtr2(VD, __VARNAME__, __EXPR__) \
//    if(this->__VARNAME__##Ptr) \
//        delete this->__VARNAME__##Ptr; \
//    this->__VARNAME__##Ptr = new std::remove_pointer<decltype(this->__VARNAME__##Ptr)>::type; \
//    auto& __VARNAME__ = *this->__VARNAME__##Ptr;
#define ReNewObjPtr2(VD, __VARNAME__, __EXPR__) \
    if(this->__VARNAME__##Ptr) \
        delete this->__VARNAME__##Ptr; \
    this->__VARNAME__##Ptr = new __EXPR__; \
    auto& __VARNAME__ = *this->__VARNAME__##Ptr;

#define CheckReNewObjPtr(...) GET_MACRO(CheckReNewObjPtr, void(), __VA_ARGS__)
#define CheckReNewObjPtr1(VD, __VARNAME__) \
    if(!this->__VARNAME__##Ptr) \
        this->__VARNAME__##Ptr = new typename std::remove_pointer<decltype(this->__VARNAME__##Ptr)>::type; \
    auto& __VARNAME__ = *this->__VARNAME__##Ptr;
#define CheckReNewObjPtr2(VD, __VARNAME__, __EXPR__) \
    if(!this->__VARNAME__##Ptr) \
        this->__VARNAME__##Ptr = new __EXPR__; \
    auto& __VARNAME__ = *this->__VARNAME__##Ptr;

#ifndef DeleteObj
#define DeleteObj(__DVARNAME__) \
    {if (__DVARNAME__ != nullptr) \
        delete __DVARNAME__; \
    __DVARNAME__ = nullptr;}
#define DeleteArr(__DVARNAME__) \
    {if (__DVARNAME__ != nullptr) \
        delete[] __DVARNAME__; \
    __DVARNAME__ = nullptr;}
#define HostDelete(__DVARNAME__) \
    { \
        if constexpr ((BxArray(decltype(__DVARNAME__)) || BxUnboundedArray(decltype(__DVARNAME__)))) \
            DeleteArr(__DVARNAME__); \
        if constexpr (!(BxArray(decltype(__DVARNAME__)) || BxUnboundedArray(decltype(__DVARNAME__)))) \
            DeleteObj(__DVARNAME__); \
    }

// Simple SET (if you have Macros.h, then use SET)
#define SSET(...) GET_MACRO(SSET, void(), __VA_ARGS__)
#define SSET2(VD,__VARNAME__,__PARAM__) \
    __VARNAME__##Ptr = __PARAM__; \
    if(!__VARNAME__##Ptr) { \
        throw ("Null Object Thrown, \"" ## #__PARAM__ "\" In Class \"" __CLASS__ "\""); \
    } \
    auto& __VARNAME__ = *__VARNAME__##Ptr;
#define SSET3(VD,__VARNAME__, __POINTER__, __PARAM__) \
    __POINTER__ = __PARAM__; \
    if(!__POINTER__) { \
        throw ("Null Object Thrown, \"" ## #__PARAM__ "\" In Class \"" __CLASS__ "\""); \
    } \
    auto& __VARNAME__ = *__POINTER__;

#if UsingMSVC
#define CudaDelete HostDelete
#else
#define CudaDelete(__DVARNAME__) \
    {if (__DVARNAME__) { \
        cudaFree(__DVARNAME__); \
        __DVARNAME__ = nullptr; \
    }}
#endif

#endif

#ifndef FreeObj
#define FreeObj(__DVARNAME__) \
    if (__DVARNAME__) { \
        free(__DVARNAME__); \
        __DVARNAME__ = nullptr; \
    }
#endif


// -----------------------------------------------------------------------------------------------------------------------------
// Math
#define GetAbs(_NUM_) ((_NUM_ < 0) ? _NUM_ * -1 : _NUM_)
// -----------------------------------------------------------------------------------------------------------------------------
// MISC

#define GetType(_IN_) RemoveRef(RemovePtr(decltype(_IN_)))

namespace RA
{
    TT2 CIN T1  Pow(const T1 FnBase, const T2 FnExp = 2.0);
    TTT CIN T   Exp(const T FnBase); // Euler's Number
    TTT CIN T   Square(const T  FnBase);
    TTT CIN T   Sqr(const T  FnBase);
    TTT CIN T   Cube(const T  FnBase);
    TTT CIN T   Sqrt(const T  FnBase);
    TTT CIN T   Log(const T  FnBase);

    TT2 CIN T1   TrimZeros(const T1 FnNum, const T2 FnAccuracy);
    TT2 CIN bool Appx(const T1& FnFirst, const T2& FnSecond, const xdbl FnAcceptibleRange = 1e-12);
    TT3 CIN bool Appx(const T1& FnFirst, const T2& FnSecond, const T3& FnEndpoint1, const T3& FnEndpoint2);
    TT2 CIN T1   ChangePercent(const T1& FnClose, const T2& FnStart);
    TT2 CIN T1   ChangeMultiplier(const T1& FnClose, const T2& FnStart);
    TT2 CIN T2   Clamp(const T1& FnObj, const T2& FnLow, const T2& FnHigh);
    TT2 CIN bool Same(const T1& FnFirst, const T2& FnSecond);
    TT1 CIN T1   Abs(const T1& FnVal) { return FnVal < 0.0L ? -FnVal : FnVal; }
    TT2 CIN T1   Max(const T1& FnLeft, const T2& FnRight) { return (FnLeft > FnRight) ? FnLeft : FnRight; }
    TT2 CIN T1   Min(const T1& FnLeft, const T2& FnRight) { return (FnLeft < FnRight) ? FnLeft : FnRight; }
    template<typename T1, typename T2, typename... TN>
    CIN T1       Max(const T1& FnFirst, const T2& FnSecond, const TN&... FnRest) { return RA::Max(RA::Max(FnFirst, FnSecond), FnRest...); }
    template<typename T1, typename T2, typename... TN>
    CIN T1       Min(const T1& FnFirst, const T2& FnSecond, const TN&... FnRest) { return RA::Min(RA::Min(FnFirst, FnSecond), FnRest...); }
    TT1 CIN T1   MSE(const T1& FnInput);
    TT1 CIN T1   Round(const T1& FnVal) { return static_cast<T1>(static_cast<long long>(FnVal + (FnVal >= 0 ? 0.5 : -0.5))); }

    TTT CIN T RoundToNearestPowerOf10(const T& FNum);
    TTT CIN T RoundToNearestNegativePowerOf10(const T& FNum);
    TTT CIN T GetInverseFraction(const T& FNum);
    TTT CIN T GetScalingFactor(const T& FNum);

    template<typename T = int> CIN T CharToInt(const char In);
}

TT2 constexpr T1 RA::Pow(const T1 FnBase, const T2 FnExp)
{
    return std::pow(FnBase, FnExp);
}

TTT constexpr T RA::Exp(const T FVal)
{
    return std::exp(FVal);
}

TTT constexpr T RA::Square(const T FnBase)
{
    return std::pow(FnBase, 2.0);
}

TTT constexpr T RA::Sqr(const T FnBase)
{
    return std::pow(FnBase, 2.0);
}

TTT constexpr T RA::Cube(const T FnBase)
{
    return std::pow(FnBase, 3.0);
}

TTT constexpr T RA::Sqrt(const T FnBase)
{
    return std::sqrt(FnBase);
}

TTT constexpr T RA::Log(const T FnBase)
{
    return std::log(FnBase);
}

// --- CUDA -----------------------------
#ifdef UsingMSVC
// Inline ___ Functions
// H = Host
// D = Device
// X = Cross Plat
// G = Global
#define IHF inline
#define IDF inline
#define IXF inline
#define IGF static

// Divergent ___ Functions
#define DDF
#define DHF
#define DXF
#endif

namespace RA
{
    enum class EHardware
    {
        Default,
        CPU,
        GPU
    };
}


TT2 constexpr T1 RA::TrimZeros(const T1 FnNum, const T2 FnAccuracy)
{
    // xint to strip zeros, then back to double type
    const T1 Places = 1.0L / FnAccuracy;
    const T1 Result = static_cast<double>(static_cast<unsigned long long>(FnNum * Places));
    return Result / (T1)Places;
}

TT2 constexpr bool RA::Appx(const T1& FnFirst, const T2& FnSecond, const xdbl FnAcceptibleRange)
{
    cvar LnDiff = RA::Abs(FnFirst - FnSecond);
    return !!(FnAcceptibleRange > LnDiff);
}

TT3 constexpr bool RA::Appx(const T1& FnFirst, const T2& FnSecond, const T3& FnEndpoint1, const T3& FnEndpoint2)
{
    cvar LnSpread = RA::Max(FnEndpoint1, FnEndpoint2) - RA::Min(FnEndpoint1, FnEndpoint2);
    cvar LnAcceptibleRange = GetInverseFraction(LnSpread) * 100.0L;
    return RA::Appx(FnFirst, FnSecond, LnAcceptibleRange);
}

TT2 CIN T1 RA::ChangePercent(const T1& FnClose, const T2& FnStart)
{
    if (FnStart == 0)
    {
        if (RA::Appx(FnStart, FnClose))
            return 0.0;

        return (FnClose > 0) ? 100.0 : -100.0;
    }

    const bool LbUnidirectional =  (FnClose > 0 && FnStart > 0) || (FnClose < 0 && FnStart < 0);
    if (LbUnidirectional)
    {
        return 100.0 * ((FnClose / FnStart) - 1.0);
        // Positive Starts
            // Positive Ratios
            // 200 / 100 - 1 = 2 - 1 = 1 for (100% higher)
            // 150 / 100 - 1 = 1.5 - 1 = 0.5 for (50% higher)

            // Negative Ratios
            //   0 / 100 - 1 =    0 - 1 = -1 for (100% lower)
            //  50 / 100 - 1 =  0.5 - 1 = -0.5 for (50% lower)
            // 100 / 100 - 1 =    1 - 1 =  0 as close approaches start
        // Negative Starts
            // Positive Ratios
            // -200 / -100 - 1 = 2 - 1 = 1 for (100% higher)
            // -150 / -100 - 1 = 1.5 - 1 = 0.5 for (50% higher)
            // Negative Ratios
            //   0 / -100 - 1 =    0 - 1 = -1 for (100% lower)
            // -50 / -100 - 1 =  0.5 - 1 = -0.5 for (50% lower)
            //-100 / -100 - 1 =    1 - 1 =  0 as close approaches start

    }
    else if (FnClose > 0 && FnStart < 0)
    {
        // Crossed upward from negative to positive: gain measured against |start|
        // (  50 - -100) /  100 = 150 / 100 =  1.5 for (150% higher)
        // ( 100 - -100) /  100 = 200 / 100 =  2.0 for (200% higher)
        // (  10 -  -10) /   10 =  20 /  10 =  2.0 for (200% higher)
        return 100.0 * ((FnClose - FnStart) / -FnStart);
    }
    else if (FnClose < 0 && FnStart > 0)
    {
        // Crossed downward from positive to negative: loss measured against start
        // ( -50 -  100) /  100 = -150 / 100 = -1.5 for (150% lower)
        // (-100 -  100) /  100 = -200 / 100 = -2.0 for (200% lower)
        // ( -10 -   10) /   10 =  -20 /  10 = -2.0 for (200% lower)
        return 100.0 * ((FnClose - FnStart) / FnStart);
    }
    else
        return 0;
}

TT2 CIN T1 RA::ChangeMultiplier(const T1& FnClose, const T2& FnStart)
{
    cvar LnRatio = RA::ChangePercent(FnClose, FnStart);
    if (LnRatio > 0)
        return  100.0 + LnRatio; // +100% =  2.0 (2x)   | +50% =  1.5
    if (LnRatio < 0)
        return -100.0 + LnRatio; // -100% = -2.0        | -50% = -1.5
    return 0; // 0% = no effect
}

TT2 CIN T2 RA::Clamp(const T1& FnObj, const T2& FnLow, const T2& FnHigh)
{
    if (FnObj < FnLow)
        return FnLow;
    if (FnObj > FnHigh)
        return FnHigh;
    return static_cast<T2>(FnObj);
}

TT2 constexpr bool RA::Same(const T1& FnFirst, const T2& FnSecond)
{
    if (FnFirst > FnSecond || FnFirst < FnSecond)
        return false;
    return true;
}

TT1 CIN T1 RA::MSE(const T1& FnInput)
{
    const auto LnAbs = RA::Abs(FnInput);
    const auto LnSquared = LnAbs * LnAbs;
    return (LnAbs < 1)
        ? LnSquared * RA::GetScalingFactor(FnInput)
        : LnSquared;
}

TTT constexpr T RA::RoundToNearestPowerOf10(const T& FNum)
{
    if (FNum <= 0) {
        return static_cast<T>(0); // Handle edge cases where FNum is zero or negative
    }

    // Ensure that the calculation is done with floating-point precision if T is a floating-point type
    if constexpr (std::is_floating_point_v<T>) {
        long double exponent = std::log10(static_cast<long double>(FNum));
        return static_cast<T>(std::pow(10.0L, std::floor(exponent)));
    }
    else {
        // For integer types, use the original calculation
        xint exponent = static_cast<xint>(std::log10(static_cast<xint>(FNum)));
        return static_cast<T>(std::pow(10, static_cast<int>(exponent)));
    }
}

TTT constexpr T RA::RoundToNearestNegativePowerOf10(const T& FNum)
{
    if (FNum <= 0) {
        return static_cast<T>(0); // Handle edge cases where FNum is zero or negative
    }

    // Ensure that the calculation is done with floating-point precision if T is a floating-point type
    if constexpr (std::is_floating_point_v<T>) {
        long double exponent = std::log10(static_cast<long double>(FNum));
        return static_cast<T>(std::pow(10.0L, -std::floor(exponent)));
    }
    else {
        // For integer types, use the original calculation
        xint exponent = static_cast<xint>(std::log10(static_cast<xint>(FNum)));
        return static_cast<T>(std::pow(10, -static_cast<int>(exponent)));
    }
}

TTT constexpr T RA::GetInverseFraction(const T& FNum) {
    // Handle edge cases where FNum is zero or negative
    if (FNum <= 0) {
        return std::numeric_limits<double>::infinity();
    }
    return std::fabs(FNum) / 1e16;
}

TTT CIN T RA::GetScalingFactor(const T& FNum)
{
    if (RA::Appx(FNum, 0))
        return 1;
    double LnMagnitude = std::log10(std::abs(FNum));
    double scalingFactor = (10.0 / std::pow(10.0, std::floor(LnMagnitude))) / 10.0;
    return scalingFactor;
    // example (FNum * FNum) GetScalingFactor(FNum) to get true MSE
}

TTT CIN T RA::CharToInt(const char In)
{

    switch (In)
    {
        case '0': return 0;
        case '1': return 1;
        case '2': return 2;
        case '3': return 3;
        case '4': return 4;
        case '5': return 5;
        case '6': return 6;
        case '7': return 7;
        case '8': return 8;
        case '9': return 9;
        default:  return -1; // invalid digit
    }
}

// --- CUDA -----------------------------

// -----------------------------------------------------------------------------------------------------------------------------
// Enums can now use cout
template<typename T>
std::ostream& operator<<(typename std::enable_if<std::is_enum<T>::value, std::ostream>::type& Stream, const T& Enum)
{
    return Stream << static_cast<typename std::underlying_type<T>::type>(Enum);
}
// -----------------------------------------------------------------------------------------------------------------------------
// General

// Safe Ref
#define SRef(__VAR__) if(__VAR__) (*__VAR__)

template<typename CallableFunctionT>
using FunctionReturnType = typename decltype(std::function{ std::declval<CallableFunctionT>() })::result_type;
#define GetFunctionReturnType(_TYPE_) FunctionReturnType<decltype(_TYPE_)>

#define PrintStart() RA::Print("Starting: ", __CLASS__, " (", __LINE__, ")")

// -----------------------------------------------------------------------------------------------------------------------------
// Exception Handling

#ifndef Begin
#define Begin() \
    try {
#endif


#ifndef __A_RESCUE_THROW__
#define __A_RESCUE_THROW__ \
    cout  << "\nException -> " << __CLASS__ <<    " (" << __LINE__ <<  ")  "
#endif

#ifndef __W_RESCUE_THROW__
#define __W_RESCUE_THROW__ \
    wcout << L"\nException -> " << __CLASS__ <<  L" (" << __LINE__ << L")  "
#endif

#undef  RescueThrow
#define RescueThrow(...) GET_MACRO(RescueThrow, void(), __VA_ARGS__)

#define RescueThrow0(VD) \
    }catch(const char* Err){ \
        __A_RESCUE_THROW__ << Err; \
        throw " "; \
    }catch(const std::exception& Err){ \
        __A_RESCUE_THROW__ << Err.what(); \
        throw " "; \
    }catch(const std::string& Err){ \
        __A_RESCUE_THROW__ << Err; \
        throw " "; \
    }catch(const std::wstring& Err){ \
        __W_RESCUE_THROW__ << Err; \
        throw " "; \
    }catch (const wchar_t* Err){ \
        __W_RESCUE_THROW__ << Err; \
        throw " "; \
    }catch(...){\
        cout << "Exception Caught: \"Unknown Handler Type\""; \
        throw " "; \
    }

// auto Lambda = std::bind(<lambda>); 
// Rescue(Lambda);
#define RescueThrow1(VD, _Lambda_) \
    }catch(const char* Err){ \
        _Lambda_(); \
        __A_RESCUE_THROW__ << Err; \
        throw " "; \
    }catch(const std::exception& Err){ \
        _Lambda_(); \
        __A_RESCUE_THROW__ << Err.what(); \
        throw " "; \
    }catch(const std::string& Err){ \
        _Lambda_(); \
        __A_RESCUE_THROW__ << Err; \
        throw " "; \
    }catch(const std::wstring& Err){ \
        _Lambda_(); \
        __W_RESCUE_THROW__ << Err; \
        throw " "; \
    }catch (const wchar_t* Err){ \
        _Lambda_(); \
        __W_RESCUE_THROW__ << Err; \
        throw " "; \
    }catch(...){\
        _Lambda_(); \
        cout << "Exception Caught: \"Unknown Handler Type\""; \
        throw " "; \
    }

#ifndef __A_RESCUE_PRINT__
#define __A_RESCUE_PRINT__ \
    cout <<   "\nException -> "<< __CLASS__ <<  " (" << __LINE__ <<  ")\n\n"
#endif 

#ifndef __W_RESCUE_PRINT__
#define __W_RESCUE_PRINT__ \
    wcout << L"\nException -> " << __CLASS__ << L" (" << __LINE__ << L")\n\n"
#endif

#undef  RescuePrint
#define RescuePrint(...) GET_MACRO(RescuePrint, void(), __VA_ARGS__)
#define FinalRescue(...) RescuePrint(__VA_ARGS__)

#define RescuePrint0(VD) \
    }catch(const char* Err){ \
        __A_RESCUE_PRINT__ << Err << '\n'; \
    }catch(const std::exception& Err){ \
        __A_RESCUE_PRINT__ << Err.what() << '\n'; \
    }catch(const std::string& Err){ \
        __A_RESCUE_PRINT__ << Err << '\n'; \
    }catch(const std::wstring& Err){ \
        __W_RESCUE_PRINT__ << Err << L'\n'; \
    }catch (const wchar_t* Err){ \
        __W_RESCUE_PRINT__ << Err << L'\n'; \
    }catch(...){\
        cout << "Exception Caught: \"Unknown Handler Type\""; \
    }

#define RescuePrint1(VD, _Lambda_) \
    }catch(const char* Err){ \
        _Lambda_(); \
        __A_RESCUE_PRINT__ << Err << '\n'; \
    }catch(const std::exception& Err){ \
        _Lambda_(); \
        __A_RESCUE_PRINT__ << Err.what() << '\n'; \
    }catch(const std::string& Err){ \
        _Lambda_(); \
        __A_RESCUE_PRINT__ << Err << '\n'; \
    }catch(const std::wstring& Err){ \
        _Lambda_(); \
        __W_RESCUE_PRINT__ << Err << L'\n'; \
    }catch (const wchar_t* Err){ \
        _Lambda_(); \
        __W_RESCUE_PRINT__ << Err << L'\n'; \
    }catch(...){\
        _Lambda_(); \
        cout << "Exception Caught: \"Unknown Handler Type\""; \
    }


#undef  Rescue
#define Rescue(...) GET_MACRO(Rescue, void(), __VA_ARGS__)
#define Rescue0(VD)           RescueThrow0(void);
#define Rescue1(VD, _Lambda_) RescueThrow1(void, _Lambda_);

#undef  FinalRescue
#define FinalRescue(...) GET_MACRO(FinalRescue, void(), __VA_ARGS__)
#define FinalRescue0(VD)           RescuePrint0(void);
#define FinalRescue1(VD, _Lambda_) RescuePrint1(void, _Lambda_);

#define WATCH(__EXPR__) Begin(); __EXPR__; Rescue();

//#if UsingNVCC
//
//#define NVBegin Begin
//#define NVRescue Rescue
//#define NVFinalRescue FinalRescue
//
//#undef Begin
//#undef Rescue
//#undef FinalRescue
//
//#define Begin()
//#define Rescue()
//#define FinalRescue()
//#endif
