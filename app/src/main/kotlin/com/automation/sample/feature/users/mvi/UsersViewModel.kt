package com.automation.sample.feature.users.mvi

import androidx.lifecycle.ViewModel
import androidx.lifecycle.viewModelScope
import com.automation.annotations.di.InjectViewModel
import com.automation.annotations.mvi.GenerateMVIViewModel
import com.automation.sample.domain.usecase.GetUsersUseCase
import com.automation.sample.domain.usecase.ObserveUsersUseCase
import kotlinx.coroutines.flow.*
import kotlinx.coroutines.launch

/**
 * EXAMPLE 13: ViewModel with MVI Pattern
 *
 * The @InjectViewModel annotation registers this ViewModel with Koin.
 * The @GenerateMVIViewModel annotation could generate boilerplate code
 * from a contract interface.
 *
 * MVI (Model-View-Intent) Architecture:
 *
 * ┌─────────────────────────────────────────────────────────────┐
 * │                         View (Compose)                       │
 * │                                                              │
 * │  ┌──────────┐    State     ┌──────────┐    Intent          │
 * │  │  Screen  │◄─────────────│ViewModel │◄───────────────────│
 * │  │          │              │          │                     │
 * │  │  @Compo- │    Effect    │  MVI     │                     │
 * │  │  sable   │◄─────────────│  Logic   │                     │
 * │  └──────────┘              └──────────┘                     │
 * └─────────────────────────────────────────────────────────────┘
 *
 * Flow:
 * 1. User interaction triggers an Intent
 * 2. ViewModel processes Intent and updates State
 * 3. State flows to View (Compose recomposes)
 * 4. Side effects are emitted as Effects (one-time events)
 */
@InjectViewModel
@GenerateMVIViewModel(UsersContract::class)
class UsersViewModel(
    private val getUsersUseCase: GetUsersUseCase,
    private val observeUsersUseCase: ObserveUsersUseCase
) : ViewModel() {

    // State: Single source of truth for UI
    private val _state = MutableStateFlow(UsersState())
    val state: StateFlow<UsersState> = _state.asStateFlow()

    // Effects: One-time events (navigation, toasts, etc.)
    private val _effects = MutableSharedFlow<UsersEffect>()
    val effects: SharedFlow<UsersEffect> = _effects.asSharedFlow()

    init {
        // Observe users from local database
        observeUsers()
        // Load initial data
        processIntent(UsersIntent.LoadUsers)
    }

    /**
     * Process user intents - main entry point for user actions
     */
    fun processIntent(intent: UsersIntent) {
        when (intent) {
            is UsersIntent.LoadUsers -> loadUsers()
            is UsersIntent.RefreshUsers -> refreshUsers()
            is UsersIntent.SelectUser -> selectUser(intent.userId)
            is UsersIntent.DeleteUser -> deleteUser(intent.userId)
            is UsersIntent.SearchUsers -> searchUsers(intent.query)
            is UsersIntent.ClearError -> clearError()
        }
    }

    private fun observeUsers() {
        viewModelScope.launch {
            observeUsersUseCase()
                .collect { users ->
                    updateState { copy(users = users) }
                }
        }
    }

    private fun loadUsers() {
        viewModelScope.launch {
            updateState { copy(isLoading = true, error = null) }

            getUsersUseCase()
                .onSuccess { users ->
                    updateState { copy(isLoading = false, users = users) }
                }
                .onFailure { error ->
                    updateState { copy(isLoading = false, error = error.message) }
                    emitEffect(UsersEffect.ShowToast("Failed to load users"))
                }
        }
    }

    private fun refreshUsers() {
        viewModelScope.launch {
            updateState { copy(isLoading = true) }

            getUsersUseCase()
                .onSuccess { users ->
                    updateState { copy(isLoading = false, users = users) }
                    emitEffect(UsersEffect.ShowToast("Users refreshed"))
                }
                .onFailure { error ->
                    updateState { copy(isLoading = false, error = error.message) }
                }
        }
    }

    private fun selectUser(userId: String) {
        updateState { copy(selectedUserId = userId) }
        viewModelScope.launch {
            emitEffect(UsersEffect.NavigateToDetail(userId))
        }
    }

    private fun deleteUser(userId: String) {
        updateState { copy(selectedUserId = userId) }
        viewModelScope.launch {
            emitEffect(UsersEffect.ShowDeleteConfirmation)
        }
    }

    private fun searchUsers(query: String) {
        updateState { copy(searchQuery = query) }
    }

    private fun clearError() {
        updateState { copy(error = null) }
    }

    // Helper functions for state management

    private fun updateState(reducer: UsersState.() -> UsersState) {
        _state.value = _state.value.reducer()
    }

    private suspend fun emitEffect(effect: UsersEffect) {
        _effects.emit(effect)
    }

    // Convenience accessor for current state
    private fun currentState(): UsersState = _state.value
}
