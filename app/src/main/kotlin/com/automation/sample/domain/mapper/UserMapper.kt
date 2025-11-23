package com.automation.sample.domain.mapper

import com.automation.annotations.domain.*
import com.automation.sample.data.local.UserEntity
import com.automation.sample.data.remote.dto.UserDto
import com.automation.sample.domain.model.User

/**
 * EXAMPLE 17: Mapper Generation
 *
 * The @GenerateMapper annotation generates object mappers between types.
 *
 * KSP will generate:
 * ```kotlin
 * object UserDtoToUserMapper {
 *     fun map(from: UserDto): User = User(
 *         id = from.userId,
 *         name = from.userName,
 *         email = from.userEmail,
 *         avatarUrl = from.avatarUrl,
 *         isActive = from.isActive
 *     )
 *
 *     fun mapList(list: List<UserDto>): List<User> = list.map { map(it) }
 * }
 * ```
 */
@GenerateMapper(
    fromClass = UserDto::class,
    toClass = User::class,
    name = "UserDtoToUser"
)
@MapField(from = "userId", to = "id")
@MapField(from = "userName", to = "name")
@MapField(from = "userEmail", to = "email")
@MapField(from = "avatarUrl", to = "avatarUrl")
@MapField(from = "isActive", to = "isActive")
interface UserDtoToUserMapperSpec {
    fun map(from: UserDto): User
}

@GenerateMapper(
    fromClass = UserEntity::class,
    toClass = User::class,
    name = "UserEntityToUser"
)
@MapField(from = "id", to = "id")
@MapField(from = "name", to = "name")
@MapField(from = "email", to = "email")
@MapField(from = "avatarUrl", to = "avatarUrl")
@MapField(from = "isActive", to = "isActive")
interface UserEntityToUserMapperSpec {
    fun map(from: UserEntity): User
}

// Manual implementations for demonstration

object UserDtoToUserMapper {
    fun map(from: UserDto): User = User(
        id = from.userId,
        name = from.userName,
        email = from.userEmail,
        avatarUrl = from.avatarUrl,
        isActive = from.isActive
    )

    fun mapList(list: List<UserDto>): List<User> = list.map { map(it) }
}

object UserEntityToUserMapper {
    fun map(from: UserEntity): User = User(
        id = from.id,
        name = from.name,
        email = from.email,
        avatarUrl = from.avatarUrl,
        isActive = from.isActive
    )

    fun mapList(list: List<UserEntity>): List<User> = list.map { map(it) }
}

object UserToUserEntityMapper {
    fun map(from: User): UserEntity = UserEntity(
        id = from.id,
        name = from.name,
        email = from.email,
        avatarUrl = from.avatarUrl,
        isActive = from.isActive
    )

    fun mapList(list: List<User>): List<UserEntity> = list.map { map(it) }
}
