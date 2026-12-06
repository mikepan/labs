package com.pixelary.bench.coroutines

import kotlinx.coroutines.CancellationException
import kotlinx.coroutines.CoroutineScope
import kotlinx.coroutines.async
import kotlinx.coroutines.awaitAll
import kotlinx.coroutines.coroutineScope
import kotlinx.coroutines.delay
import kotlinx.coroutines.flow.Flow
import kotlinx.coroutines.flow.channelFlow
import kotlinx.coroutines.flow.flow
import kotlinx.coroutines.flow.flowOn
import kotlinx.coroutines.sync.Semaphore
import kotlinx.coroutines.sync.withPermit
import kotlinx.coroutines.withTimeoutOrNull
import kotlin.time.Duration
import kotlin.time.Duration.Companion.milliseconds

data class RetryPolicy(
    val attempts: Int = 3,
    val initialDelay: Duration = 100.milliseconds,
    val multiplier: Double = 2.0,
    val maxDelay: Duration = 2_000.milliseconds,
)

class ItemFailedException(message: String, cause: Throwable? = null) : Exception(message, cause)

suspend fun <T> retryWithBackoff(policy: RetryPolicy, block: suspend (attempt: Int) -> T): T {
    var delayMillis = policy.initialDelay.inWholeMilliseconds
    var lastFailure: Throwable? = null
    repeat(policy.attempts) { index ->
        try {
            return block(index + 1)
        } catch (cancelled: CancellationException) {
            throw cancelled
        } catch (failure: Throwable) {
            lastFailure = failure
            if (index < policy.attempts - 1) {
                delay(delayMillis)
                delayMillis = (delayMillis * policy.multiplier)
                    .toLong()
                    .coerceAtMost(policy.maxDelay.inWholeMilliseconds)
            }
        }
    }
    throw ItemFailedException("failed after ${policy.attempts} attempts", lastFailure)
}

suspend fun <T, R> List<T>.mapConcurrently(limit: Int, transform: suspend (T) -> R): List<R> =
    coroutineScope {
        val permits = Semaphore(limit)
        map { item ->
            async {
                permits.withPermit { transform(item) }
            }
        }.awaitAll()
    }

fun <T> Flow<T>.debounced(window: Duration): Flow<T> = flow {
    var pending: T? = null
    var pendingToken = 0
    collect { value ->
        pending = value
        val token = ++pendingToken
        delay(window.inWholeMilliseconds)
        if (token == pendingToken) {
            emit(pending as T)
        }
    }
}

fun <T> Flow<T>.chunkedBySize(maxSize: Int): Flow<List<T>> = channelFlow {
    val buffer = mutableListOf<T>()
    collect { value ->
        buffer += value
        if (buffer.size >= maxSize) {
            send(buffer.toList())
            buffer.clear()
        }
    }
    if (buffer.isNotEmpty()) send(buffer.toList())
}

fun pollingFlow(
    interval: Duration,
    timeout: Duration,
    fetch: suspend () -> String?,
): Flow<String> = flow {
    val deadline = System.currentTimeMillis() + timeout.inWholeMilliseconds
    while (System.currentTimeMillis() < deadline) {
        val result = withTimeoutOrNull(interval.inWholeMilliseconds) { fetch() }
        if (result != null) {
            emit(result)
            return@flow
        }
        delay(interval.inWholeMilliseconds)
    }
}.flowOn(kotlinx.coroutines.Dispatchers.IO)

class WorkerPool<T, R>(
    private val scope: CoroutineScope,
    private val limit: Int,
    private val handle: suspend (T) -> R,
) {
    suspend fun submit(items: List<T>): List<Result<R>> = coroutineScope {
        items.map { item ->
            async {
                runCatching { handle(item) }
            }
        }.awaitAll()
    }
}
