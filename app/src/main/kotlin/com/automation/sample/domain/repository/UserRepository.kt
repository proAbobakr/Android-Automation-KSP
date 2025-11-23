package com.automation.sample.domain.repository

import com.automation.sample.domain.model.User
import kotlinx.coroutines.flow.Flow

/**
 * Domain Repository Interface
 *
 * This is the domain layer's interface for user data operations.
 * The implementation will be in the data layer.
 *
 * In a fully generated setup, you would use:
 *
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
 * }
 * ```
 */
interface UserRepository {
    suspend fun getUsers(page: Int = 0, pageSize: Int = 20): Result<List<User>>
    suspend fun getUserById(id: String): Result<User?>
    suspend fun createUser(user: User): Result<User>
    suspend fun updateUser(user: User): Result<User>
    suspend fun deleteUser(id: String): Result<Unit>
    fun observeUsers(): Flow<List<User>>
}
