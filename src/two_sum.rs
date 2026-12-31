use std::collections::HashMap;

/// # Problem
/// You are given an array of integers nums and an integer target, return indices
/// of the two numbers such that they add up to target. You may assume that each
/// input would have exactly one solution, and you may not use the same element
/// twice. You can return the answer in any order.
pub fn main() {
    println!("nums = [2,7,11,15], target = 9");
    println!("\tindices = {:?}", two_sum(Vec::from([2, 7, 11, 15]), 9));

    println!("nums = [3,2,4], target = 6");
    println!("\tindices = {:?}", two_sum(Vec::from([3, 2, 4]), 6));
}

/// # Solution
/// During each iteration, the current value is used to calculate its
/// complement [target - current value].
///
/// A [HashMap] stores previously visited values as keys and their indices
/// as values, Before caching the current value, we check weather its
/// complement already exists in the map.
///
/// If a complement is found. its previously cached index and the
/// current index returns as result.
///
/// Checking before caching ensures the same element is not used twice.
fn two_sum(nums: Vec<i32>, target: i32) -> Vec<i32> {
    let mut cache: HashMap<i32, i32> = HashMap::new();

    for i in 0..nums.len() {
        let complement = target - nums[i];
        let previous_index = cache.get(&complement);

        if previous_index.is_some() {
            return vec![*previous_index.expect("previous_index can not be empty"), i as i32]
        }

        cache.insert(nums[i], i as i32);
    }

    vec![]
}
