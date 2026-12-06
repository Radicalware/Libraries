#pragma once

/*
* Copyright[2019][Joel Leagues aka Scourge]
* Scourge /at\ protonmail /dot\ com
* www.Radicalware.com
* https://www.youtube.com/channel/UCivwmYxoOdDT3GmDnD0CfQA/playlists
*
* Licensed under the Apache License, Version 2.0 (the "License");
* you may not use this file except in compliance with the License.
* You may obtain a copy of the License at
*
* http ://www.apache.org/licenses/LICENSE-2.0
*
* Unless required by applicable law or agreed to in writing, software
* distributed under the License is distributed on an "AS IS" BASIS,
* WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
* See the License for the specific language governing permissions and
* limitations under the License.
*/

#include "BaseXMap.h"

template<typename K, typename V, typename H>
class xmap<K,V*,H> : public BaseXMap<K,V*,H>
{
private:
    // All of the pointers are allocated on an "As-Needed Basis"
    xvector<const K*>* m_keys = nullptr;             // used for setting orders to your keys 
    xmap<V*, const K*>* m_rev_map = nullptr;   // go from KVPs to VKPs

public:
    // ======== INITALIZATION ========================================================================
    using BaseXMap<K,V*,H>::BaseXMap;
    using BaseXMap<K,V*,H>::operator=;
    inline ~xmap();

    inline void AddPair(const K& one, V* two);
    // ======== INITALIZATION ========================================================================
    // ======== RETREVAL =============================================================================

    inline constexpr xvector<K> GetKeys() const;
    inline constexpr xvector<V*> GetValues() const;
    inline constexpr K GetKeyFromValue(const V& input) const; // for Key-Value-Pairs
    inline constexpr xvector<const K*> GetCache() const;       // remember to allocate 

    inline constexpr V Key(const K& input) const; // ------|
    inline constexpr V GetValueFrom(const K& input) const;//--|--all 3 are the same

    // ======== RETREVAL =============================================================================
    // ======== BOOLS ================================================================================

    inline constexpr bool Has(const K& input) const; // has implies key

    inline constexpr bool HasValue(const V& input) const;          // for Key-Value-Pairs
    inline constexpr bool HasValueInLists(const V& input) const; // for <string, vector<string>>

    inline constexpr bool operator()(const K& iKey) const;
    inline constexpr bool operator()(const K& iKey, const V& iValue) const;

    // TODO REMOVE
    //inline V& operator[](const K& key);
    //inline const V& operator[](const K& key) const;

    inline V& operator[](const K& key);
    inline const V& operator[](const K& key) const;

    inline V*& KeyPtr(const K& key);
    inline V* const& KeyPtr(const K& key) const;

    inline void operator+=(const xmap<K,V*,H>& other);
    inline xmap<K,V*,H> operator+(const xmap<K,V*,H>& other) const;

    inline size_t Size() const;

    // ======== BOOLS ================================================================================
    // ======== Functional ===========================================================================
    inline constexpr xvector<const K*>* AllocateKeys();
    inline xmap<V*, const K*>* AllocateReverseMap();

    inline constexpr xvector<const K*> GetCachedKeys() const; // remember to allocate 
    inline xmap<V*, const K*> GetCachedRevMap() const; // remember to allocate 

    template<typename F>
    inline void Sort(F func);

    template<typename F, typename... A>
    inline void Proc(F&& function, A&& ...Args);
    template<typename F, typename... A>
    inline void ThreadProc(F&& function, A&& ...Args);

    // R = Return Type  ||  T = Nexus Type
    template<typename R = K, typename F, typename ...A>
    inline constexpr xvector<R> ForEach(F&& function, A&& ...Args);
    template<typename T = K, typename R = T, typename F, typename ...A>
    inline xvector<xp<R>> ForEachThread(F&& function, A&& ...Args);

    inline constexpr std::map<K,V*,H> ToStdMap() const;
    inline constexpr std::unordered_map<K,V*,H> ToStdUnorderedMap() const;

    inline void Remove(const K& Key);

    inline void Print() const;
    inline void Print(int num) const;
    // ======== Functional ===========================================================================
};

// ======== INITALIZATION ========================================================================

template<typename K, typename V, typename H>
inline xmap<K,V*,H>::~xmap()
{
    if (m_keys != nullptr)
        delete m_keys;

    if (m_rev_map != nullptr)
        delete m_rev_map;
}

//template<typename K, typename V, typename H>
//inline xmap<K,V*,H>::xmap()
//{
//}
//template<typename K, typename V, typename H>
//inline xmap<K,V*,H>::xmap(const xmap<K,V*,H>& other) :
//    std::unordered_map<K,V*,H>(other.begin(), other.end()) {}
//template<typename K, typename V, typename H>
//inline xmap<K,V*,H>::xmap(xmap<K,V*,H>&& other) noexcept :
//    std::unordered_map<K,V*,H>(std::move(other)) { }
//
//template<typename K, typename V, typename H>
//inline xmap<K,V*,H>::xmap(const std::unordered_map<K,V*,H>& other) :
//    std::unordered_map<K,V*,H>(other.begin(), other.end()) {}
//template<typename K, typename V, typename H>
//inline xmap<K,V*,H>::xmap(std::unordered_map<K,V*,H>&& other) noexcept :
//    std::unordered_map<K,V*,H>(std::move(other)) { }
//
//template<typename K, typename V, typename H>
//inline xmap<K,V*,H>::xmap(const std::map<K,V*,H>& other) :
//    std::unordered_map<K,V*,H>(other.begin(), other.end()) {}
//template<typename K, typename V, typename H>
//inline xmap<K,V*,H>::xmap(std::map<K,V*,H>&& other) noexcept :
//    std::unordered_map<K,V*,H>(std::make_move_iterator(other.begin()), std::make_move_iterator(other.end())) { }


template<typename K, typename V, typename H>
inline void xmap<K,V*,H>::AddPair(const K& one, V* two)
{
    this->insert_or_assign(one, two);
}

namespace RA
{
    template<typename K, typename V, typename H>
    void XMapAddToArray(xmap<K, xvector<V*>>& FMap, const K FKey, V* FValue)
    {
        if (FMap.Has(FKey))
            FMap[FKey] << FValue;
        else
            FMap.AddPair(FKey, { FValue });
    }

    template<typename K1, typename K2, typename V>
    void XMapAdd(xmap<K1, xmap<K2, V*>>& FMap, const K1& FKey1, const K2& FKey2, V* FValue)
    {
        if (FMap.Has(FKey1))
            FMap[FKey1].AddPair(FKey2, FValue);
        else
            FMap.AddPair(FKey1, { {FKey2, FValue} });
    }
};

// ======== INITALIZATION ========================================================================
// ======== RETREVAL =============================================================================

template<typename K, typename V, typename H>
inline constexpr xvector<K> xmap<K,V*,H>::GetKeys() const
{
    xvector<K> vec;
    for (typename std::unordered_map<K,V*,H>::const_iterator iter = this->begin(); iter != this->end(); ++iter)
        vec.push_back(iter->first);
    return vec;
}

template<typename K, typename V, typename H>
inline constexpr xvector<V*> xmap<K,V*,H>::GetValues() const
{
    xvector<V> vec;
    for (typename std::unordered_map<K,V*,H>::const_iterator iter = this->begin(); iter != this->end(); ++iter)
        vec.push_back(*iter->second);
    return vec;
}

template<typename K, typename V, typename H>
inline constexpr K xmap<K,V*,H>::GetKeyFromValue(const V& input) const
{
    for (typename std::unordered_map<K,V*,H>::const_iterator iter = this->begin(); iter != this->end(); ++iter) {
        if (*iter->second == input)
            return iter->first;
    }
    return K();
}


template<typename K, typename V, typename H>
inline constexpr xvector<const K*> xmap<K,V*,H>::GetCache() const
{
    if (m_keys == nullptr)
        return xvector<const K*>();
    return *m_keys;
}

template<typename K, typename V, typename H>
inline constexpr V xmap<K,V*,H>::Key(const K& input) const
{
    auto it = this->find(input);
    if (it == this->end())
        ThrowIt("No Key: ", input);
    else
        return it->second;
}
template<typename K, typename V, typename H>
inline constexpr V xmap<K,V*,H>::GetValueFrom(const K& input) const
{
    auto it = this->find(input);
    if (it == this->end())
        ThrowIt("No Key: ", input);
    else
        return it->second;
}
// ======== RETREVAL =============================================================================
// ======== BOOLS ================================================================================

template<typename K, typename V, typename H>
inline constexpr bool xmap<K,V*,H>::Has(const K& input) const
{
    auto it = this->find(input);
    if (it == this->end())
        return false;
    else
        return true;
}

template<typename K, typename V, typename H>
inline constexpr bool xmap<K,V*,H>::HasValue(const V& input) const
{
    for (typename std::unordered_map<K,V*,H>::const_iterator iter = this->begin(); iter != this->end(); ++iter) {
        if (*iter->second == input)
            return true;
    }
    return false;
}

template<typename K, typename V, typename H>
inline constexpr bool xmap<K,V*,H>::HasValueInLists(const V& input) const
{
    for (typename std::unordered_map<K,V*,H>::const_iterator map_iter = this->begin(); map_iter != this->end(); ++map_iter) {
        for (typename V::iterator lst_iter = map_iter->second->begin(); lst_iter != map_iter->second->end(); lst_iter++) {
            if (input == *lst_iter)
                return true;
        }
    }
    return false;
}


template<typename K, typename V, typename H>
inline constexpr bool xmap<K,V*,H>::operator()(const K& iKey) const
{
    if (this->Has(iKey))
        return true;
    else
        return false;
}

template<typename K, typename V, typename H>
inline constexpr bool xmap<K,V*,H>::operator()(const K& iKey, const V& iValue) const
{
    if (this->Key(iKey) == iValue)
        return true;
    else
        return false;
}

// TODO REMOVE
//template<typename K, typename V, typename H>
//inline const V& xmap<K,V*,H>::operator[](const K& key) const
//{
//    return (*this)[key];
//}
//
//template<typename K, typename V, typename H>
//inline V& xmap<K,V*,H>::operator[](const K& key)
//{
//    return (*this)[key];
//}

template<typename K, typename V, typename H>
inline V& xmap<K,V*,H>::operator[](const K& key)
{
    auto it = this->find(key);
    if (it == this->end())
        ThrowIt("No Key: ", key);
    if (it->second == nullptr)
        ThrowIt(key, " has nullptr value");
    return *it->second;
}

template<typename K, typename V, typename H>
inline const V& xmap<K,V*,H>::operator[](const K& key) const
{
    auto it = this->find(key);
    if (it == this->end())
        ThrowIt("No Key: ", key);
    if (it->second == nullptr)
        ThrowIt(key, " has nullptr value");
    return *it->second;
}

template<typename K, typename V, typename H>
inline V*& xmap<K,V*,H>::KeyPtr(const K& key)
{
    auto it = this->find(key);
    if (it == this->end())
        ThrowIt("No Key: ", key);
    return it->second;
}

template<typename K, typename V, typename H>
inline V* const& xmap<K,V*,H>::KeyPtr(const K& key) const
{
    auto it = this->find(key);
    if (it == this->end())
        ThrowIt("No Key: ", key);
    return it->second;
}

template<typename K, typename V, typename H>
inline void xmap<K,V*,H>::operator+=(const xmap<K,V*,H>& other)
{
    this->insert(other.begin(), other.end());
}

template<typename K, typename V, typename H>
inline xmap<K,V*,H> xmap<K,V*,H>::operator+(const xmap<K,V*,H>& other) const
{
    xmap<K, V> rmap = *this;
    rmap += other;
    return rmap;

}

template<typename K, typename V, typename H>
inline size_t xmap<K,V*,H>::Size() const
{
    return this->size();
}

// ======== BOOLS ================================================================================
// ======== Functional ===========================================================================
template<typename K, typename V, typename H>
inline constexpr xvector<const K*>* xmap<K,V*,H>::AllocateKeys()
{
    if (m_keys == nullptr)
        m_keys = new xvector<const K*>;
    else
        m_keys->clear();

    for (typename std::unordered_map<K,V*,H>::iterator iter = this->begin(); iter != this->end(); ++iter)
        m_keys->push_back(&iter->first);
    return m_keys;
}


template<typename K, typename V, typename H>
inline xmap<V*, const K*>* xmap<K,V*,H>::AllocateReverseMap()
{
    if (m_rev_map == nullptr)
        m_rev_map = new xmap<V*, const K*>;
    else
        m_rev_map->clear();

    for (typename std::unordered_map<K,V*,H>::iterator iter = this->begin(); iter != this->end(); ++iter)
        m_rev_map->AddPair(iter->second, &iter->first);

    return m_rev_map;
}


template<typename K, typename V, typename H>
inline constexpr xvector<const K*> xmap<K,V*,H>::GetCachedKeys() const
{
    if (m_keys == nullptr)
        return xvector<const K*>();
    return *m_keys;
}

template<typename K, typename V, typename H>
inline xmap<V*, const K*> xmap<K,V*,H>::GetCachedRevMap() const
{
    return *m_rev_map;
}

template<typename K, typename V, typename H>
template<typename F>
inline void xmap<K,V*,H>::Sort(F func)
{
    std::sort(m_keys->begin(), m_keys->end(), func);
}

template<typename K, typename V, typename H>
template<typename F, typename... A>
inline void xmap<K,V*,H>::Proc(F&& function, A&& ...Args)
{
    for (typename xmap<K,V*,H>::iterator iter = this->begin(); iter != this->end(); ++iter){
        if (function(iter->first, iter->second, std::forward<A>(Args)...))
            break;
    }
}

template<typename K, typename V, typename H>
template<typename F, typename... A>
inline void xmap<K,V*,H>::ThreadProc(F&& function, A&& ...Args)
{
    for (typename xmap<K,V*,H>::iterator iter = this->begin(); iter != this->end(); ++iter)
        Nexus<>::AddTaskPair(function, iter->first, *iter->second, std::ref(Args)...);
}

template<typename K, typename V, typename H>
template<typename R, typename F, typename ...A>
inline constexpr xvector<R> xmap<K,V*,H>::ForEach(F&& function, A&& ...Args)
{
    xvector<R> vret;
    for (typename std::unordered_map<K,V*,H>::iterator iter = this->begin(); iter != this->end(); ++iter)
        vret.push_back(function(iter->first, iter->second, std::forward<A>(Args)...));
    return vret;
}

template<typename K, typename V, typename H>
template<typename T, typename R, typename F, typename ...A>
inline xvector<xp<R>> xmap<K,V*,H>::ForEachThread(F&& function, A&& ...Args)
{
    Nexus<R> LoNexus;
    LoNexus.Disable();
    for (typename std::unordered_map<K, V*, H>::iterator iter = this->begin(); iter != this->end(); ++iter)
        LoNexus.AddTaskPair(function, iter->first, *iter->second, std::ref(Args)...);
    LoNexus.Enable();
    LoNexus.WaitAll();
    return LoNexus.GetAllPtrs();
}

template<typename K, typename V, typename H>
inline constexpr std::map<K,V*,H> xmap<K,V*,H>::ToStdMap() const
{
    std::map<K,V*,H> stdmap;
    stdmap.insert(this->begin(), this->end());
    return stdmap;
}

template<typename K, typename V, typename H>
inline constexpr std::unordered_map<K,V*,H> xmap<K,V*,H>::ToStdUnorderedMap() const
{
    return *this;
}


template<typename K, typename V, typename H>
inline void xmap<K, V*, H>::Remove(const K& Key)
{
    auto it = this->find(Key);
    if (it != this->end()) {
        this->erase(it);
    }
}

template<typename K, typename V, typename H>
inline void xmap<K,V*,H>::Print() const
{
    typename std::unordered_map<K,V*,H>::const_iterator iter;
    size_t max_size = 0;
    for (iter = this->begin(); iter != this->end(); ++iter) {
        if (iter->first.size() > max_size)
            max_size = iter->first.size();
    }

    for (iter = this->begin(); iter != this->end(); ++iter)
        std::cout << iter->first << std::string(max_size - iter->first.size() + 3, '.') << *iter->second << std::endl;
}

template<typename K, typename V, typename H>
inline void xmap<K,V*,H>::Print(int num) const
{
    this->Print();
    char* new_lines = static_cast<char*>(calloc(static_cast<size_t>(num) + 1, sizeof(char)));
    // calloc was used instead of "new" because "new" would give un-wanted after-effects.
    for (int i = 0; i < num; i++)
#pragma warning(suppress:6011) // we are derferencing a pointer, but assigning it a value at the same time
        new_lines[i] = '\n';
    std::cout << new_lines;
    free(new_lines);
}

// ======== Functional ===========================================================================
