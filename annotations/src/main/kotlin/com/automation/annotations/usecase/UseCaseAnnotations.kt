package com.automation.annotations.usecase

import kotlin.reflect.KClass

/**
 * KSP Annotation: Generates a Use Case class following Clean Architecture patterns.
 *
 * This annotation generates:
 * - Use case class with invoke operator
 * - Proper coroutine support with Dispatchers
 * - Result wrapper for error handling
 * - Koin module registration
 *
 * @param name The name of the generated use case (without "UseCase" suffix)
 * @param repositoryClass The repository interface this use case depends on
 * @param dispatcher The coroutine dispatcher to use (IO, Default, Main, Unconfined)
 *
 * Example:
 * ```kotlin
 * @GenerateUseCase(
 *     name = "GetUsers",
 *     repositoryClass = UserRepository::class,
 *     dispatcher = DispatcherType.IO
 * )
 * interface GetUsersUseCaseSpec {
 *     @UseCaseInput val page: Int
 *     @UseCaseInput val pageSize: Int
 *     @UseCaseOutput val result: List<User>
 * }
 * ```
 *
 * Generated:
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
@Target(AnnotationTarget.CLASS)
@Retention(AnnotationRetention.SOURCE)
annotation class GenerateUseCase(
    val name: String = "",
    val repositoryClass: KClass<*> = Any::class,
    val dispatcher: DispatcherType = DispatcherType.IO
)

/**
 * Specifies the coroutine dispatcher for use case execution.
 */
enum class DispatcherType {
    IO,
    DEFAULT,
    MAIN,
    UNCONFINED
}

/**
 * Marks a property as input parameter for the use case.
 */
@Target(AnnotationTarget.PROPERTY, AnnotationTarget.VALUE_PARAMETER)
@Retention(AnnotationRetention.SOURCE)
annotation class UseCaseInput

/**
 * Marks a property as the output/return type of the use case.
 */
@Target(AnnotationTarget.PROPERTY, AnnotationTarget.FUNCTION)
@Retention(AnnotationRetention.SOURCE)
annotation class UseCaseOutput

/**
 * Generates a FlowUseCase that returns a Flow instead of a suspend function.
 *
 * Example:
 * ```kotlin
 * @GenerateFlowUseCase(
 *     name = "ObserveUsers",
 *     repositoryClass = UserRepository::class
 * )
 * interface ObserveUsersUseCaseSpec {
 *     @UseCaseOutput val users: Flow<List<User>>
 * }
 * ```
 */
@Target(AnnotationTarget.CLASS)
@Retention(AnnotationRetention.SOURCE)
annotation class GenerateFlowUseCase(
    val name: String = "",
    val repositoryClass: KClass<*> = Any::class
)
