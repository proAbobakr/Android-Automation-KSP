package com.automation.sample.domain.usecase

import com.automation.annotations.di.Factory
import com.automation.annotations.usecase.*
import com.automation.sample.domain.model.User
import com.automation.sample.domain.repository.UserRepository
import kotlinx.coroutines.CoroutineDispatcher
import kotlinx.coroutines.Dispatchers
import kotlinx.coroutines.flow.Flow
import kotlinx.coroutines.withContext

/**
 * EXAMPLE 5: Use Case Generation Specification
 *
 * The @GenerateUseCase annotation creates a use case class.
 *
 * KSP will generate:
 * ```kotlin
 * class GetUsersUseCase(
 *     private val repository: UserRepository,
 *     private val dispatcher: CoroutineDispatcher = Dispatchers.IO
 * ) {
 *     suspend operator fun invoke(page: Int, pageSize: Int): Result<List<User>> =
 *         withContext(dispatcher) {
 *             runCatching { repository.getUsers(page, pageSize) }
 *         }
 * }
 * ```
 */
@GenerateUseCase(
    name = "GetUsers",
    repositoryClass = UserRepository::class,
    dispatcher = DispatcherType.IO
)
interface GetUsersUseCaseSpec {
    @UseCaseInput
    val page: Int

    @UseCaseInput
    val pageSize: Int

    @UseCaseOutput
    val result: List<User>
}

/**
 * EXAMPLE 6: Flow Use Case Specification
 *
 * For reactive use cases that return a Flow.
 */
@GenerateFlowUseCase(
    name = "ObserveUsers",
    repositoryClass = UserRepository::class
)
interface ObserveUsersUseCaseSpec {
    @UseCaseOutput
    val users: Flow<List<User>>
}

// Manual implementation for demonstration
@Factory(binds = [GetUsersUseCase::class])
class GetUsersUseCase(
    private val repository: UserRepository,
    private val dispatcher: CoroutineDispatcher = Dispatchers.IO
) {
    suspend operator fun invoke(page: Int = 0, pageSize: Int = 20): Result<List<User>> =
        withContext(dispatcher) {
            repository.getUsers(page, pageSize)
        }
}

@Factory
class GetUserByIdUseCase(
    private val repository: UserRepository,
    private val dispatcher: CoroutineDispatcher = Dispatchers.IO
) {
    suspend operator fun invoke(id: String): Result<User?> =
        withContext(dispatcher) {
            repository.getUserById(id)
        }
}

@Factory
class ObserveUsersUseCase(
    private val repository: UserRepository
) {
    operator fun invoke(): Flow<List<User>> = repository.observeUsers()
}
