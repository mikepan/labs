package com.pixelary.bench.compose

import androidx.compose.foundation.clickable
import androidx.compose.foundation.layout.Arrangement
import androidx.compose.foundation.layout.Column
import androidx.compose.foundation.layout.PaddingValues
import androidx.compose.foundation.layout.Row
import androidx.compose.foundation.layout.fillMaxSize
import androidx.compose.foundation.layout.fillMaxWidth
import androidx.compose.foundation.layout.padding
import androidx.compose.foundation.lazy.LazyColumn
import androidx.compose.foundation.lazy.items
import androidx.compose.foundation.text.BasicTextField
import androidx.compose.material3.Button
import androidx.compose.material3.CircularProgressIndicator
import androidx.compose.material3.MaterialTheme
import androidx.compose.material3.Text
import androidx.compose.runtime.Composable
import androidx.compose.runtime.LaunchedEffect
import androidx.compose.runtime.getValue
import androidx.compose.runtime.mutableStateOf
import androidx.compose.runtime.remember
import androidx.compose.runtime.setValue
import androidx.compose.ui.Alignment
import androidx.compose.ui.Modifier
import androidx.compose.ui.text.style.TextOverflow
import androidx.compose.ui.unit.dp
import androidx.lifecycle.ViewModel
import androidx.lifecycle.viewModelScope
import kotlinx.coroutines.Job
import kotlinx.coroutines.delay
import kotlinx.coroutines.flow.MutableStateFlow
import kotlinx.coroutines.flow.StateFlow
import kotlinx.coroutines.flow.asStateFlow
import kotlinx.coroutines.launch

data class Photo(
    val id: String,
    val title: String,
    val author: String,
    val width: Int,
    val height: Int,
)

sealed interface GalleryState {
    data object Loading : GalleryState
    data class Ready(val photos: List<Photo>, val endReached: Boolean) : GalleryState
    data class Failed(val message: String) : GalleryState
}

class GalleryViewModel(
    private val repository: PhotoRepository,
    private val pageSize: Int = 30,
) : ViewModel() {
    private val mutableState = MutableStateFlow<GalleryState>(GalleryState.Loading)
    val state: StateFlow<GalleryState> = mutableState.asStateFlow()

    private var nextPage = 0
    private var loadJob: Job? = null

    fun search(query: String) {
        loadJob?.cancel()
        nextPage = 0
        mutableState.value = GalleryState.Loading
        loadJob = viewModelScope.launch {
            delay(250)
            load(reset = true, query = query)
        }
    }

    fun loadMore(query: String) {
        val ready = mutableState.value as? GalleryState.Ready ?: return
        if (ready.endReached || loadJob?.isActive == true) return
        loadJob = viewModelScope.launch { load(reset = false, query = query) }
    }

    private suspend fun load(reset: Boolean, query: String) {
        try {
            val page = repository.search(query, nextPage, pageSize)
            val existing = if (reset) emptyList() else (mutableState.value as? GalleryState.Ready)?.photos.orEmpty()
            nextPage += 1
            mutableState.value = GalleryState.Ready(existing + page.photos, page.photos.size < pageSize)
        } catch (failure: Exception) {
            mutableState.value = GalleryState.Failed(failure.message ?: "Unable to load photos")
        }
    }
}

interface PhotoRepository {
    suspend fun search(query: String, page: Int, pageSize: Int): PhotoPage
}

data class PhotoPage(val photos: List<Photo>, val total: Int)

@Composable
fun GalleryScreen(viewModel: GalleryViewModel) {
    var query by remember { mutableStateOf("") }
    val state = viewModel.state.value

    Column(modifier = Modifier.fillMaxSize().padding(16.dp)) {
        SearchField(
            value = query,
            onValueChange = {
                query = it
                viewModel.search(it)
            },
        )
        when (state) {
            GalleryState.Loading -> CenteredProgress()
            is GalleryState.Failed -> ErrorMessage(state.message, onRetry = { viewModel.search(query) })
            is GalleryState.Ready -> PhotoList(
                photos = state.photos,
                onLoadMore = { viewModel.loadMore(query) },
            )
        }
    }
}

@Composable
private fun SearchField(value: String, onValueChange: (String) -> Unit) {
    BasicTextField(
        value = value,
        onValueChange = onValueChange,
        singleLine = true,
        modifier = Modifier.fillMaxWidth().padding(bottom = 12.dp),
        decorationBox = { inner ->
            if (value.isEmpty()) {
                Text("Search photos", style = MaterialTheme.typography.bodyLarge)
            }
            inner()
        },
    )
}

@Composable
private fun PhotoList(photos: List<Photo>, onLoadMore: () -> Unit) {
    LazyColumn(
        contentPadding = PaddingValues(vertical = 8.dp),
        verticalArrangement = Arrangement.spacedBy(8.dp),
    ) {
        items(photos, key = { it.id }) { photo ->
            PhotoRow(photo)
        }
        item {
            LaunchedEffect(photos.size) { onLoadMore() }
            CenteredProgress()
        }
    }
}

@Composable
private fun PhotoRow(photo: Photo) {
    Row(
        modifier = Modifier.fillMaxWidth().clickable { },
        verticalAlignment = Alignment.CenterVertically,
        horizontalArrangement = Arrangement.SpaceBetween,
    ) {
        Column(modifier = Modifier.weight(1f)) {
            Text(photo.title, maxLines = 1, overflow = TextOverflow.Ellipsis)
            Text(photo.author, style = MaterialTheme.typography.labelMedium)
        }
        Text("${photo.width}×${photo.height}")
    }
}

@Composable
private fun CenteredProgress() {
    Row(
        modifier = Modifier.fillMaxWidth().padding(16.dp),
        horizontalArrangement = Arrangement.Center,
    ) {
        CircularProgressIndicator()
    }
}

@Composable
private fun ErrorMessage(message: String, onRetry: () -> Unit) {
    Column(horizontalAlignment = Alignment.CenterHorizontally) {
        Text(message, color = MaterialTheme.colorScheme.error)
        Button(onClick = onRetry) { Text("Retry") }
    }
}
