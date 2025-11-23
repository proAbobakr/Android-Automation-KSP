package com.automation.sample.data.local

import androidx.room.*
import com.automation.annotations.data.*
import kotlinx.coroutines.flow.Flow

/**
 * EXAMPLE 10: DAO Generation Specification
 *
 * The @GenerateDao annotation generates a Room DAO interface.
 *
 * KSP will generate:
 * ```kotlin
 * @Dao
 * interface UserDao {
 *     @Query("SELECT * FROM users ORDER BY name")
 *     fun observeAll(): Flow<List<UserEntity>>
 *
 *     @Query("SELECT * FROM users WHERE id = :id")
 *     suspend fun getById(id: String): UserEntity?
 *
 *     @Insert(onConflict = OnConflictStrategy.REPLACE)
 *     suspend fun insertAll(users: List<UserEntity>)
 *
 *     @Delete
 *     suspend fun delete(user: UserEntity)
 * }
 * ```
 */
@GenerateDao(entityClass = UserEntity::class, name = "User")
interface UserDaoSpec {
    @DaoQuery("SELECT * FROM users ORDER BY name")
    fun observeAll(): Flow<List<UserEntity>>

    @DaoQuery("SELECT * FROM users WHERE id = :id")
    suspend fun getById(id: String): UserEntity?

    @DaoInsert(onConflict = OnConflictStrategy.REPLACE)
    suspend fun insertAll(users: List<UserEntity>)

    @DaoDelete
    suspend fun delete(user: UserEntity)
}

// Manual implementation for demonstration
@Dao
interface UserDao {
    @Query("SELECT * FROM users ORDER BY name")
    fun observeAll(): Flow<List<UserEntity>>

    @Query("SELECT * FROM users WHERE id = :id")
    suspend fun getById(id: String): UserEntity?

    @Query("SELECT * FROM users")
    suspend fun getAll(): List<UserEntity>

    @Insert(onConflict = androidx.room.OnConflictStrategy.REPLACE)
    suspend fun insertAll(users: List<UserEntity>)

    @Insert(onConflict = androidx.room.OnConflictStrategy.REPLACE)
    suspend fun insert(user: UserEntity)

    @Update
    suspend fun update(user: UserEntity)

    @Delete
    suspend fun delete(user: UserEntity)

    @Query("DELETE FROM users WHERE id = :id")
    suspend fun deleteById(id: String)
}
