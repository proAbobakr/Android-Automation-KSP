package com.automation.sample.feature.users.mvi

import com.automation.annotations.mvi.*
import com.automation.sample.domain.model.User

/**
 * EXAMPLE 12: MVI Contract Generation
 *
 * The @GenerateMVI annotation generates the complete MVI architecture:
 * - State data class
 * - Intent sealed interface
 * - Effect sealed interface
 * - Base ViewModel
 *
 * KSP will generate:
 *
 * ```kotlin
 * // UsersState.kt
 * data class UsersState(
 *     val isLoading: Boolean = false,
 *     val users: List<User> = emptyList(),
 *     val error: String? = null,
 *     val selectedUserId: String? = null
 * )
 *
 * // UsersIntent.kt
 * sealed interface UsersIntent {
 *     data object LoadUsers : UsersIntent
 *     data object RefreshUsers : UsersIntent
 *     data class SelectUser(val userId: String) : UsersIntent
 *     data class DeleteUser(val userId: String) : UsersIntent
 *     data class SearchUsers(val query: String) : UsersIntent
 * }
 *
 * // UsersEffect.kt
 * sealed interface UsersEffect {
 *     data class NavigateToDetail(val userId: String) : UsersEffect
 *     data class ShowToast(val message: String) : UsersEffect
 *     data object ShowDeleteConfirmation : UsersEffect
 * }
 *
 * // UsersViewModel.kt
 * abstract class UsersViewModel : ViewModel() {
 *     private val _state = MutableStateFlow(initialState())
 *     val state: StateFlow<UsersState> = _state
 *
 *     private val _effects = MutableSharedFlow<UsersEffect>()
 *     val effects: SharedFlow<UsersEffect> = _effects
 *
 *     abstract fun initialState(): UsersState
 *     abstract fun handleIntent(intent: UsersIntent)
 *
 *     protected fun updateState(reducer: UsersState.() -> UsersState) { ... }
 *     protected suspend fun emitEffect(effect: UsersEffect) { ... }
 * }
 * ```
 */
@GenerateMVI(
    stateName = "UsersState",
    generateEffects = true
)
interface UsersContract {
    // State properties
    @StateProperty(defaultValue = "false")
    val isLoading: Boolean

    @StateProperty(defaultValue = "emptyList()")
    val users: List<User>

    @StateProperty(defaultValue = "null")
    val error: String?

    @StateProperty(defaultValue = "null")
    val selectedUserId: String?

    @StateProperty(defaultValue = "\"\"")
    val searchQuery: String

    // Intents (user actions)
    @Intent
    fun loadUsers()

    @Intent
    fun refreshUsers()

    @Intent
    fun selectUser(userId: String)

    @Intent
    fun deleteUser(userId: String)

    @Intent
    fun searchUsers(query: String)

    @Intent
    fun clearError()

    // Effects (side effects / one-time events)
    @Effect
    fun navigateToDetail(userId: String)

    @Effect
    fun showToast(message: String)

    @Effect
    fun showDeleteConfirmation()
}

// Manual implementations for demonstration

/**
 * State: Immutable data class representing UI state
 */
data class UsersState(
    val isLoading: Boolean = false,
    val users: List<User> = emptyList(),
    val error: String? = null,
    val selectedUserId: String? = null,
    val searchQuery: String = ""
) {
    val filteredUsers: List<User>
        get() = if (searchQuery.isBlank()) {
            users
        } else {
            users.filter {
                it.name.contains(searchQuery, ignoreCase = true) ||
                it.email.contains(searchQuery, ignoreCase = true)
            }
        }
}

/**
 * Intent: Sealed interface representing user actions
 */
sealed interface UsersIntent {
    data object LoadUsers : UsersIntent
    data object RefreshUsers : UsersIntent
    data class SelectUser(val userId: String) : UsersIntent
    data class DeleteUser(val userId: String) : UsersIntent
    data class SearchUsers(val query: String) : UsersIntent
    data object ClearError : UsersIntent
}

/**
 * Effect: Sealed interface for one-time side effects
 */
sealed interface UsersEffect {
    data class NavigateToDetail(val userId: String) : UsersEffect
    data class ShowToast(val message: String) : UsersEffect
    data object ShowDeleteConfirmation : UsersEffect
}
