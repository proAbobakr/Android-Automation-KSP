package com.automation.annotations.repository

import kotlin.reflect.KClass

/**
 * KSP Annotation: Generates Repository interface and implementation.
 *
 * This annotation generates:
 * - Repository interface with defined methods
 * - Repository implementation with remote/local data source handling
 * - Proper error handling and mapping
 * - Koin module registration
 *
 * @param name The repository name (without "Repository" suffix)
 * @param remoteDataSource The remote data source class
 * @param localDataSource The local data source class (optional, for caching)
 * @param entityClass The domain entity class
 *
 * Example:
 * ```kotlin
 * @GenerateRepository(
 *     name = "User",
 *     remoteDataSource = UserApi::class,
 *     localDataSource = UserDao::class,
 *     entityClass = User::class
 * )
 * interface UserRepositorySpec {
 *     @RepositoryMethod(cacheStrategy = CacheStrategy.NETWORK_FIRST)
 *     suspend fun getUsers(page: Int, pageSize: Int): List<User>
 *
 *     @RepositoryMethod(cacheStrategy = CacheStrategy.CACHE_FIRST)
 *     suspend fun getUserById(id: String): User?
 *
 *     @RepositoryMethod(cacheStrategy = CacheStrategy.NETWORK_ONLY)
 *     suspend fun createUser(user: User): User
 * }
 * ```
 */
@Target(AnnotationTarget.CLASS)
@Retention(AnnotationRetention.SOURCE)
annotation class GenerateRepository(
    val name: String = "",
    val remoteDataSource: KClass<*> = Any::class,
    val localDataSource: KClass<*> = Any::class,
    val entityClass: KClass<*> = Any::class
)

/**
 * Marks a method in the repository specification with caching strategy.
 *
 * @param cacheStrategy The caching strategy to use
 * @param cacheTimeout Cache timeout in milliseconds (default: 5 minutes)
 */
@Target(AnnotationTarget.FUNCTION)
@Retention(AnnotationRetention.SOURCE)
annotation class RepositoryMethod(
    val cacheStrategy: CacheStrategy = CacheStrategy.NETWORK_FIRST,
    val cacheTimeout: Long = 300_000L // 5 minutes
)

/**
 * Defines caching strategies for repository methods.
 */
enum class CacheStrategy {
    /** Always fetch from network, update cache */
    NETWORK_ONLY,
    /** Try network first, fallback to cache on failure */
    NETWORK_FIRST,
    /** Try cache first, fetch from network if cache miss or stale */
    CACHE_FIRST,
    /** Only use cache, never fetch from network */
    CACHE_ONLY,
    /** Return cache immediately, then fetch network and update */
    STALE_WHILE_REVALIDATE
}

/**
 * Generates a simple repository without caching (remote only).
 *
 * Example:
 * ```kotlin
 * @GenerateSimpleRepository(
 *     name = "Auth",
 *     remoteDataSource = AuthApi::class
 * )
 * interface AuthRepositorySpec {
 *     suspend fun login(email: String, password: String): AuthToken
 *     suspend fun logout()
 *     suspend fun refreshToken(token: String): AuthToken
 * }
 * ```
 */
@Target(AnnotationTarget.CLASS)
@Retention(AnnotationRetention.SOURCE)
annotation class GenerateSimpleRepository(
    val name: String = "",
    val remoteDataSource: KClass<*> = Any::class
)
