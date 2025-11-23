package com.automation.sample.data.repository

import com.automation.annotations.di.Singleton
import com.automation.annotations.repository.*
import com.automation.sample.data.local.UserDao
import com.automation.sample.data.local.UserEntity
import com.automation.sample.data.remote.UserApi
import com.automation.sample.data.remote.dto.UserDto
import com.automation.sample.domain.model.User
import com.automation.sample.domain.repository.UserRepository
import kotlinx.coroutines.flow.Flow
import kotlinx.coroutines.flow.map

/**
 * EXAMPLE 11: Repository Generation Specification
 *
 * The @GenerateRepository annotation generates repository interface
 * and implementation with caching strategies.
 *
 * KSP will generate:
 * ```kotlin
 * interface UserRepository {
 *     suspend fun getUsers(page: Int, pageSize: Int): List<User>
 *     suspend fun getUserById(id: String): User?
 * }
 *
 * class UserRepositoryImpl(
 *     private val remoteDataSource: UserApi,
 *     private val localDataSource: UserDao
 * ) : UserRepository {
 *     override suspend fun getUsers(page: Int, pageSize: Int): List<User> {
 *         // NETWORK_FIRST strategy implementation
 *     }
 * }
 * ```
 */
@GenerateRepository(
    name = "User",
    remoteDataSource = UserApi::class,
    localDataSource = UserDao::class,
    entityClass = User::class
)
interface UserRepositoryGenerationSpec {
    @RepositoryMethod(cacheStrategy = CacheStrategy.NETWORK_FIRST)
    suspend fun getUsers(page: Int, pageSize: Int): List<User>

    @RepositoryMethod(cacheStrategy = CacheStrategy.CACHE_FIRST)
    suspend fun getUserById(id: String): User?

    @RepositoryMethod(cacheStrategy = CacheStrategy.NETWORK_ONLY)
    suspend fun createUser(user: User): User
}

// Manual implementation for demonstration
@Singleton(binds = [UserRepository::class])
class UserRepositoryImpl(
    private val api: UserApi,
    private val dao: UserDao
) : UserRepository {

    override suspend fun getUsers(page: Int, pageSize: Int): Result<List<User>> {
        return runCatching {
            // Network First Strategy: Try network, cache result, fallback to cache
            try {
                val remoteUsers = api.getUsers(page, pageSize)
                val entities = remoteUsers.map { UserEntity.fromDomain(it.toDomain()) }
                dao.insertAll(entities)
                remoteUsers.map { it.toDomain() }
            } catch (e: Exception) {
                // Fallback to cache on network failure
                dao.getAll().map { it.toDomain() }
            }
        }
    }

    override suspend fun getUserById(id: String): Result<User?> {
        return runCatching {
            // Cache First Strategy: Try cache, fetch from network if miss
            val cached = dao.getById(id)
            if (cached != null) {
                cached.toDomain()
            } else {
                val remote = api.getUserById(id)
                dao.insert(UserEntity.fromDomain(remote.toDomain()))
                remote.toDomain()
            }
        }
    }

    override suspend fun createUser(user: User): Result<User> {
        return runCatching {
            val dto = UserDto.fromDomain(user)
            val created = api.createUser(dto)
            val entity = UserEntity.fromDomain(created.toDomain())
            dao.insert(entity)
            created.toDomain()
        }
    }

    override suspend fun updateUser(user: User): Result<User> {
        return runCatching {
            val dto = UserDto.fromDomain(user)
            val updated = api.updateUser(user.id, dto)
            dao.update(UserEntity.fromDomain(updated.toDomain()))
            updated.toDomain()
        }
    }

    override suspend fun deleteUser(id: String): Result<Unit> {
        return runCatching {
            api.deleteUser(id)
            dao.deleteById(id)
        }
    }

    override fun observeUsers(): Flow<List<User>> {
        return dao.observeAll().map { entities ->
            entities.map { it.toDomain() }
        }
    }
}
