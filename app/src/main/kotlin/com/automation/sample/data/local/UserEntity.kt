package com.automation.sample.data.local

import androidx.room.*
import com.automation.annotations.data.*
import com.automation.sample.domain.model.User

/**
 * EXAMPLE 9: Room Entity Generation Specification
 *
 * The @GenerateRoomEntity annotation generates a Room entity with
 * proper annotations and mapping functions.
 *
 * KSP will generate:
 * ```kotlin
 * @Entity(
 *     tableName = "users",
 *     indices = [Index(value = ["email"])]
 * )
 * data class UserEntity(
 *     @PrimaryKey val id: String,
 *     @ColumnInfo(name = "name") val name: String,
 *     @ColumnInfo(name = "email") val email: String,
 *     @ColumnInfo(name = "avatar_url") val avatarUrl: String?,
 *     @ColumnInfo(name = "is_active") val isActive: Boolean
 * ) {
 *     fun toDomain(): User = User(...)
 *     companion object {
 *         fun fromDomain(domain: User): UserEntity = UserEntity(...)
 *     }
 * }
 * ```
 */
@GenerateRoomEntity(tableName = "users", entityClass = User::class)
data class UserEntitySpec(
    @EntityField(isPrimaryKey = true)
    val id: String,

    @EntityField
    val name: String,

    @EntityField(columnName = "email", indexed = true)
    val email: String,

    @EntityField(columnName = "avatar_url", nullable = true)
    val avatarUrl: String?,

    @EntityField(columnName = "is_active")
    val isActive: Boolean
)

// Manual implementation for demonstration
@Entity(
    tableName = "users",
    indices = [Index(value = ["email"])]
)
data class UserEntity(
    @PrimaryKey val id: String,
    @ColumnInfo(name = "name") val name: String,
    @ColumnInfo(name = "email") val email: String,
    @ColumnInfo(name = "avatar_url") val avatarUrl: String?,
    @ColumnInfo(name = "is_active") val isActive: Boolean
) {
    fun toDomain(): User = User(
        id = id,
        name = name,
        email = email,
        avatarUrl = avatarUrl,
        isActive = isActive
    )

    companion object {
        fun fromDomain(domain: User): UserEntity = UserEntity(
            id = domain.id,
            name = domain.name,
            email = domain.email,
            avatarUrl = domain.avatarUrl,
            isActive = domain.isActive
        )
    }
}
