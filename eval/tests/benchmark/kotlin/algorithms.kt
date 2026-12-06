package com.pixelary.bench.algorithms

import java.util.PriorityQueue
import kotlin.math.abs

data class Edge<T>(val from: T, val to: T, val weight: Int = 1)

class Graph<T> {
    private val adjacency = linkedMapOf<T, MutableList<Edge<T>>>()

    fun addNode(node: T) {
        adjacency.getOrPut(node) { mutableListOf() }
    }

    fun addEdge(from: T, to: T, weight: Int = 1, directed: Boolean = true) {
        addNode(from)
        addNode(to)
        adjacency.getValue(from).add(Edge(from, to, weight))
        if (!directed) {
            adjacency.getValue(to).add(Edge(to, from, weight))
        }
    }

    fun depthFirst(start: T): List<T> {
        val visited = mutableSetOf<T>()
        val order = mutableListOf<T>()
        val stack = ArrayDeque<T>().apply { addLast(start) }
        while (stack.isNotEmpty()) {
            val node = stack.removeLast()
            if (!visited.add(node)) continue
            order += node
            adjacency[node].orEmpty().asReversed().forEach { stack.addLast(it.to) }
        }
        return order
    }

    fun shortestPaths(source: T): Map<T, Int> {
        val distances = adjacency.keys.associateWith { Int.MAX_VALUE }.toMutableMap()
        if (source !in distances) return emptyMap()
        distances[source] = 0
        val queue = PriorityQueue<Pair<T, Int>>(compareBy { it.second })
        queue += source to 0
        while (queue.isNotEmpty()) {
            val (node, distance) = queue.poll()
            if (distance > distances.getValue(node)) continue
            adjacency[node].orEmpty().forEach { edge ->
                val candidate = distance + edge.weight
                if (candidate < distances.getValue(edge.to)) {
                    distances[edge.to] = candidate
                    queue += edge.to to candidate
                }
            }
        }
        return distances.filterValues { it != Int.MAX_VALUE }
    }

    fun topologicalOrder(): List<T>? {
        val incoming = adjacency.keys.associateWith { 0 }.toMutableMap()
        adjacency.values.flatten().forEach { edge -> incoming[edge.to] = incoming.getValue(edge.to) + 1 }
        val ready = ArrayDeque(incoming.filterValues { it == 0 }.keys)
        val order = mutableListOf<T>()
        while (ready.isNotEmpty()) {
            val node = ready.removeFirst()
            order += node
            adjacency[node].orEmpty().forEach { edge ->
                val remaining = incoming.getValue(edge.to) - 1
                incoming[edge.to] = remaining
                if (remaining == 0) ready.addLast(edge.to)
            }
        }
        return order.takeIf { it.size == adjacency.size }
    }
}

class LruCache<K, V>(private val capacity: Int) {
    init {
        require(capacity > 0) { "capacity must be positive" }
    }

    private val entries = object : LinkedHashMap<K, V>(capacity, 0.75f, true) {
        override fun removeEldestEntry(eldest: MutableMap.MutableEntry<K, V>): Boolean = size > capacity
    }

    fun get(key: K): V? = entries[key]

    fun put(key: K, value: V): V? = entries.put(key, value)

    fun snapshot(): Map<K, V> = LinkedHashMap(entries)
}

fun IntArray.lowerBound(target: Int): Int {
    var low = 0
    var high = size
    while (low < high) {
        val middle = (low + high) ushr 1
        if (this[middle] < target) low = middle + 1 else high = middle
    }
    return low
}

fun maxSlidingWindow(values: IntArray, width: Int): IntArray {
    require(width > 0) { "width must be positive" }
    if (values.isEmpty()) return IntArray(0)
    val result = IntArray(values.size - width + 1)
    val candidates = ArrayDeque<Int>()
    values.indices.forEach { index ->
        while (candidates.isNotEmpty() && candidates.first() <= index - width) {
            candidates.removeFirst()
        }
        while (candidates.isNotEmpty() && values[candidates.last()] <= values[index]) {
            candidates.removeLast()
        }
        candidates.addLast(index)
        if (index >= width - 1) {
            result[index - width + 1] = values[candidates.first()]
        }
    }
    return result
}

fun closestPair(values: List<Int>): Pair<Int, Int>? {
    if (values.size < 2) return null
    val sorted = values.sorted()
    return sorted.zipWithNext().minByOrNull { (left, right) -> abs(right - left) }
}
