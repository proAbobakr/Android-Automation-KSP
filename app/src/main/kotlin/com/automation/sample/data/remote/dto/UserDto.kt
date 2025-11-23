package com.automation.sample.data.remote.dto

import com.automation.annotations.data.DtoField
import com.automation.annotations.data.GenerateDto
import com.automation.sample.domain.model.User
import com.squareup.moshi.Json
import com.squareup.moshi.JsonClass

/**
 * EXAMPLE 8: DTO Generation Specification
 *
 * The @GenerateDto annotation generates a DTO with Moshi annotations
 * and automatic mapping to/from domain entities.
 *
 * KSP will generate:
 * ```kotlin
 * @JsonClass(generateAdapter = true)
 * data class UserDto(
 *     @Json(name = "user_id") val userId: String,
 *     @Json(name = "user_name") val userName: String,
 *     @Json(name = "user_email") val userEmail: String,
 *     @Json(name = "avatar_url") val avatarUrl: String?,
 *     @Json(name = "is_active") val isActive: Boolean
 * ) {
 *     fun toDomain(): User = User(
 *         id = userId,
 *         name = userName,
 *         email = userEmail,
 *         avatarUrl = avatarUrl,
 *         isActive = isActive
 *     )
 *
 *     companion object {
 *         fun fromDomain(entity: User): UserDto = UserDto(...)
 *     }
 * }
 * ```
 */
@GenerateDto(entityClass = User::class, name = "User")
data class UserDtoSpec(
    @DtoField(mappedTo = "id", jsonName = "user_id")
    val userId: String,

    @DtoField(mappedTo = "name", jsonName = "user_name")
    val userName: String,

    @DtoField(mappedTo = "email", jsonName = "user_email")
    val userEmail: String,

    @DtoField(mappedTo = "avatarUrl", jsonName = "avatar_url")
    val avatarUrl: String?,

    @DtoField(mappedTo = "isActive", jsonName = "is_active")
    val isActive: Boolean
)

// Manual implementation for demonstration
@JsonClass(generateAdapter = true)
data class UserDto(
    @Json(name = "user_id") val userId: String,
    @Json(name = "user_name") val userName: String,
    @Json(name = "user_email") val userEmail: String,
    @Json(name = "avatar_url") val avatarUrl: String?,
    @Json(name = "is_active") val isActive: Boolean
) {
    fun toDomain(): User = User(
        id = userId,
        name = userName,
        email = userEmail,
        avatarUrl = avatarUrl,
        isActive = isActive
    )

    companion object {
        fun fromDomain(entity: User): UserDto = UserDto(
            userId = entity.id,
            userName = entity.name,
            userEmail = entity.email,
            avatarUrl = entity.avatarUrl,
            isActive = entity.isActive
        )
    }
}
