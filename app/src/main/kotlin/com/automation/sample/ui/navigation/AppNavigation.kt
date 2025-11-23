package com.automation.sample.ui.navigation

import androidx.compose.runtime.Composable
import androidx.navigation.compose.NavHost
import androidx.navigation.compose.composable
import androidx.navigation.compose.rememberNavController
import com.automation.sample.feature.users.ui.UsersScreen

/**
 * Main navigation graph for the sample application.
 *
 * In a real project, you would use @GenerateNavGraph annotation:
 *
 * ```kotlin
 * @GenerateNavGraph(
 *     startDestination = "users",
 *     name = "App"
 * )
 * interface AppNavGraphSpec {
 *     @NavDestination val users: UsersScreenSpec
 *     @NavDestination val userDetail: UserDetailScreenSpec
 * }
 * ```
 */
@Composable
fun AppNavigation() {
    val navController = rememberNavController()

    NavHost(
        navController = navController,
        startDestination = "users"
    ) {
        composable("users") {
            UsersScreen(
                onNavigateToDetail = { userId ->
                    navController.navigate("users/$userId")
                }
            )
        }

        composable("users/{userId}") { backStackEntry ->
            val userId = backStackEntry.arguments?.getString("userId") ?: ""
            // UserDetailScreen(userId = userId)
        }
    }
}
