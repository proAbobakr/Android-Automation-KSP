package com.automation.sample.feature.users.ui

import android.widget.Toast
import androidx.compose.foundation.clickable
import androidx.compose.foundation.layout.*
import androidx.compose.foundation.lazy.LazyColumn
import androidx.compose.foundation.lazy.items
import androidx.compose.material3.*
import androidx.compose.runtime.*
import androidx.compose.ui.Alignment
import androidx.compose.ui.Modifier
import androidx.compose.ui.platform.LocalContext
import androidx.compose.ui.unit.dp
import com.automation.annotations.compose.*
import com.automation.sample.domain.model.User
import com.automation.sample.feature.users.mvi.*
import org.koin.androidx.compose.koinViewModel

/**
 * EXAMPLE 14: Compose Screen Generation
 *
 * The @GenerateScreen annotation generates a complete Compose screen with:
 * - Navigation route object
 * - Screen composable with ViewModel injection
 * - State collection from ViewModel
 * - Effect handling
 * - Content composable (stateless)
 * - Preview function
 *
 * KSP will generate:
 * ```kotlin
 * object UsersScreenRoute {
 *     const val route = "users"
 * }
 *
 * @Composable
 * fun UsersScreen(
 *     viewModel: UsersViewModel = koinViewModel(),
 *     onNavigate: (String) -> Unit = {}
 * ) {
 *     val state by viewModel.state.collectAsStateWithLifecycle()
 *
 *     LaunchedEffect(Unit) {
 *         viewModel.effects.collect { effect ->
 *             when (effect) {
 *                 is UsersEffect.NavigateToDetail -> onNavigate("users/${effect.userId}")
 *                 // ...
 *             }
 *         }
 *     }
 *
 *     UsersContent(
 *         state = state,
 *         onIntent = viewModel::processIntent
 *     )
 * }
 * ```
 */
@GenerateScreen(
    route = "users",
    viewModelClass = UsersViewModel::class,
    generatePreview = true
)
interface UsersScreenSpec {
    @ScreenContent
    fun Content(
        state: UsersState,
        onIntent: (UsersIntent) -> Unit
    )
}

// Manual implementation for demonstration

@Composable
fun UsersScreen(
    viewModel: UsersViewModel = koinViewModel(),
    onNavigateToDetail: (String) -> Unit = {}
) {
    val state by viewModel.state.collectAsState()
    val context = LocalContext.current

    // Handle effects (one-time events)
    LaunchedEffect(Unit) {
        viewModel.effects.collect { effect ->
            when (effect) {
                is UsersEffect.NavigateToDetail -> {
                    onNavigateToDetail(effect.userId)
                }
                is UsersEffect.ShowToast -> {
                    Toast.makeText(context, effect.message, Toast.LENGTH_SHORT).show()
                }
                is UsersEffect.ShowDeleteConfirmation -> {
                    // Show confirmation dialog
                }
            }
        }
    }

    UsersContent(
        state = state,
        onIntent = viewModel::processIntent
    )
}

@Composable
private fun UsersContent(
    state: UsersState,
    onIntent: (UsersIntent) -> Unit
) {
    Column(
        modifier = Modifier
            .fillMaxSize()
            .padding(16.dp)
    ) {
        // Header
        Text(
            text = "Users",
            style = MaterialTheme.typography.headlineMedium,
            modifier = Modifier.padding(bottom = 16.dp)
        )

        // Search field
        OutlinedTextField(
            value = state.searchQuery,
            onValueChange = { onIntent(UsersIntent.SearchUsers(it)) },
            label = { Text("Search users") },
            modifier = Modifier.fillMaxWidth(),
            singleLine = true
        )

        Spacer(modifier = Modifier.height(16.dp))

        // Error message
        state.error?.let { error ->
            Card(
                colors = CardDefaults.cardColors(
                    containerColor = MaterialTheme.colorScheme.errorContainer
                ),
                modifier = Modifier
                    .fillMaxWidth()
                    .padding(bottom = 16.dp)
            ) {
                Row(
                    modifier = Modifier.padding(16.dp),
                    verticalAlignment = Alignment.CenterVertically
                ) {
                    Text(
                        text = error,
                        color = MaterialTheme.colorScheme.onErrorContainer,
                        modifier = Modifier.weight(1f)
                    )
                    TextButton(onClick = { onIntent(UsersIntent.ClearError) }) {
                        Text("Dismiss")
                    }
                }
            }
        }

        // Loading or content
        Box(modifier = Modifier.fillMaxSize()) {
            if (state.isLoading && state.users.isEmpty()) {
                CircularProgressIndicator(
                    modifier = Modifier.align(Alignment.Center)
                )
            } else {
                LazyColumn(
                    modifier = Modifier.fillMaxSize(),
                    verticalArrangement = Arrangement.spacedBy(8.dp)
                ) {
                    items(
                        items = state.filteredUsers,
                        key = { it.id }
                    ) { user ->
                        UserCard(
                            user = user,
                            isSelected = user.id == state.selectedUserId,
                            onClick = { onIntent(UsersIntent.SelectUser(user.id)) },
                            onDelete = { onIntent(UsersIntent.DeleteUser(user.id)) }
                        )
                    }

                    if (state.filteredUsers.isEmpty() && !state.isLoading) {
                        item {
                            Text(
                                text = if (state.searchQuery.isNotEmpty()) {
                                    "No users match your search"
                                } else {
                                    "No users found"
                                },
                                modifier = Modifier
                                    .fillMaxWidth()
                                    .padding(32.dp),
                                style = MaterialTheme.typography.bodyLarge
                            )
                        }
                    }
                }

                // Pull to refresh indicator
                if (state.isLoading && state.users.isNotEmpty()) {
                    LinearProgressIndicator(
                        modifier = Modifier
                            .fillMaxWidth()
                            .align(Alignment.TopCenter)
                    )
                }
            }

            // Refresh FAB
            FloatingActionButton(
                onClick = { onIntent(UsersIntent.RefreshUsers) },
                modifier = Modifier
                    .align(Alignment.BottomEnd)
                    .padding(16.dp)
            ) {
                Text("↻")
            }
        }
    }
}

/**
 * EXAMPLE 15: Component Generation
 *
 * The @GenerateComponent annotation generates a Composable function
 * from a specification interface.
 */
@GenerateComponent(name = "UserCard", generatePreview = true)
interface UserCardSpec {
    @ComponentParam
    val user: User

    @ComponentParam(defaultValue = "false")
    val isSelected: Boolean

    @ComponentParam
    val onClick: () -> Unit

    @ComponentParam(defaultValue = "{}")
    val onDelete: () -> Unit
}

// Manual implementation
@Composable
fun UserCard(
    user: User,
    isSelected: Boolean = false,
    onClick: () -> Unit,
    onDelete: () -> Unit = {}
) {
    Card(
        modifier = Modifier
            .fillMaxWidth()
            .clickable(onClick = onClick),
        colors = CardDefaults.cardColors(
            containerColor = if (isSelected) {
                MaterialTheme.colorScheme.primaryContainer
            } else {
                MaterialTheme.colorScheme.surface
            }
        ),
        elevation = CardDefaults.cardElevation(
            defaultElevation = if (isSelected) 4.dp else 1.dp
        )
    ) {
        Row(
            modifier = Modifier
                .fillMaxWidth()
                .padding(16.dp),
            verticalAlignment = Alignment.CenterVertically
        ) {
            // Avatar placeholder
            Surface(
                modifier = Modifier.size(48.dp),
                shape = MaterialTheme.shapes.medium,
                color = MaterialTheme.colorScheme.primary
            ) {
                Box(contentAlignment = Alignment.Center) {
                    Text(
                        text = user.name.firstOrNull()?.uppercase() ?: "?",
                        color = MaterialTheme.colorScheme.onPrimary,
                        style = MaterialTheme.typography.titleMedium
                    )
                }
            }

            Spacer(modifier = Modifier.width(16.dp))

            Column(modifier = Modifier.weight(1f)) {
                Text(
                    text = user.name,
                    style = MaterialTheme.typography.titleMedium
                )
                Text(
                    text = user.email,
                    style = MaterialTheme.typography.bodyMedium,
                    color = MaterialTheme.colorScheme.onSurfaceVariant
                )
                if (!user.isActive) {
                    Text(
                        text = "Inactive",
                        style = MaterialTheme.typography.labelSmall,
                        color = MaterialTheme.colorScheme.error
                    )
                }
            }

            IconButton(onClick = onDelete) {
                Text("🗑️")
            }
        }
    }
}
